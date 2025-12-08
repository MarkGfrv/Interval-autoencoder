#pragma once

#include "dyadic_rational/DyadicRational.hpp"
#include "graph/BackwardGraph.hpp"
#include <memory>             
#include <functional>         
#include <vector>
#include <algorithm>          
#include <stdexcept>          
#include <initializer_list>
#include <fstream>
#include <cmath>
#include <set>
#include <random>

class DiffInterval; 
using DiffIntervalPtr = std::shared_ptr<DiffInterval>;
using DiffIntervalWeakPtr = std::weak_ptr<DiffInterval>;

/**
 * Генератор для уникальных идентификаторов.
 */
static std::atomic<NodeID> GLOBAL_LOC_ID{1};

/**
 * Класс, который хранит граф вычислений (граф прямого прохода)
 */
class AutoGradGraph {
public:
    static std::vector<DiffIntervalPtr> graph;

    static BackwardGraph* active_backward_graph; 
    static size_t active_time;

    static void set_context(BackwardGraph& bg, TimeStamp time) {
        active_backward_graph = &bg;
        active_time = time;
    }

    static std::pair<DyadicRational, DyadicRational> get_val(NodeID id) {
        if (!active_backward_graph) return {DyadicRational(0), DyadicRational(0)};
        return active_backward_graph->get_value(id, active_time);
    }

    static NodeID get_next_id() {
        return GLOBAL_LOC_ID.load();
    }

    static void reset_id_counter(NodeID id) {
        GLOBAL_LOC_ID.store(id);
    }

    static void clear_graph() { graph.clear(); }
};

struct Location {
    NodeID id;
    std::set<NodeID> parents;

    Location() {
        id = GLOBAL_LOC_ID.fetch_add(1, std::memory_order_relaxed);
    }

    /**
     * Создание наследника от одного родителя (F-переход).
     */
    Location(NodeID parent_id) {
        id = GLOBAL_LOC_ID.fetch_add(1, std::memory_order_relaxed);
        parents.insert(parent_id);
    }

    /**
     * Создание наследника от двух родителей (сложение, умножение интервалов).
     */
    Location(NodeID p1, NodeID p2) {
        id = GLOBAL_LOC_ID.fetch_add(1, std::memory_order_relaxed);
        parents.insert(p1);
        parents.insert(p2);
    }

    void merge_history(const Location& other) {
        parents.insert(other.parents.begin(), other.parents.end());
    }
};

/**
 * Структура для представления непрерывного интервала, границы которого представлены
 * двоично-рациональными числами. lb и ub - типы границ (true - закрытые, open - открытые).
 */
struct SubInterval {
    Location loc; 
    bool lb;
    bool ub;

    SubInterval(bool _lb, bool _ub) 
        : loc(), lb(_lb), ub(_ub) {}
    
    SubInterval(NodeID p_id, bool _lb, bool _ub) 
        : loc(p_id), lb(_lb), ub(_ub) {}

    SubInterval(NodeID p1, NodeID p2, bool _lb, bool _ub)
        : loc(p1, p2), lb(_lb), ub(_ub) {}
};

/**
 * Класс, представляющий интервал. Интервал может состоять из нескольких непрерывных интервалов.
 */
class DiffInterval {
public:
    std::vector<SubInterval> sub_intervals;
    
    std::function<void(BackwardGraph&, TimeStamp)> _backward;

    DiffInterval() : _backward([](BackwardGraph&, TimeStamp){}) {}

    DiffInterval(const DyadicRational& l, const DyadicRational& u) {
        SubInterval sub(true, true);
        NodeID my_id = sub.loc.id;
        
        sub_intervals.push_back(sub);
        
        if (AutoGradGraph::active_backward_graph) {
            AutoGradGraph::active_backward_graph->set_value(my_id, AutoGradGraph::active_time, l, u);
        }
        
        _backward = [](BackwardGraph&, TimeStamp){};
    }

    DiffInterval(const DyadicRational& val) : DiffInterval(val, val) {}
    
    DiffInterval(const std::vector<SubInterval>& subs) 
        : sub_intervals(subs), _backward([](BackwardGraph&, TimeStamp){}) {}

    /**
     * F-переход вверх.
     * Разбивает интервал на части с шагом dh.
     */
    void f_transition_up(int dh) {
        if (dh <= 1) return;

        int power = 0;
        int temp = dh;
        while (temp > 1) { temp >>= 1; power++; }

        std::vector<SubInterval> new_subs;
        new_subs.reserve(sub_intervals.size() * dh);

        BackwardGraph* bg = AutoGradGraph::active_backward_graph;
        TimeStamp t = AutoGradGraph::active_time;

        for (const auto& sub : sub_intervals) {
            auto [l, u] = AutoGradGraph::get_val(sub.loc.id);

            DyadicRational width = u - l;
            DyadicRational step = width.div_pow2(power);

            DyadicRational current_l = l;
            for (int i = 0; i < dh; ++i) {
                DyadicRational current_u = current_l + step;
                bool new_lb = (i == 0) ? sub.lb : true;
                bool new_ub = (i == dh - 1) ? sub.ub : false;
                
                SubInterval new_sub(sub.loc.id, new_lb, new_ub);
                
                if (bg) {
                    bg->set_value(new_sub.loc.id, t, current_l, current_u);
                }

                new_subs.push_back(new_sub);
                current_l = current_u;
            }
        }
        sub_intervals = new_subs;
    }

    DyadicRational get_global_lower() const {
        if (sub_intervals.empty()) return DyadicRational(0);
        return AutoGradGraph::get_val(sub_intervals[0].loc.id).first;
    }

    DyadicRational get_global_upper() const {
        if (sub_intervals.empty()) return DyadicRational(0);
        DyadicRational max_u = AutoGradGraph::get_val(sub_intervals[0].loc.id).second;
        
        for (size_t i = 1; i < sub_intervals.size(); ++i) {
            DyadicRational current_u = AutoGradGraph::get_val(sub_intervals[i].loc.id).second;
            if (current_u > max_u) max_u = current_u;
        }
        return max_u; 
    }

    void backward(BackwardGraph& bg, TimeStamp time) {
        for(const auto& sub : sub_intervals) {
            bg.add_gradient(sub.loc.id, time, DyadicRational(1), DyadicRational(1));
        }
        
        for (auto it = AutoGradGraph::graph.rbegin(); it != AutoGradGraph::graph.rend(); ++it) {
            (*it)->_backward(bg, time);
        }
    }
    
    double get_lower_double() const { return get_global_lower().to_double_approx(); }
    double get_upper_double() const { return get_global_upper().to_double_approx(); }

    void serialize(std::ofstream& out, BackwardGraph& bg, TimeStamp t) const {
        uint32_t count = static_cast<uint32_t>(sub_intervals.size());
        out.write(reinterpret_cast<const char*>(&count), sizeof(uint32_t));
        
        for (const auto& sub : sub_intervals) {
            auto [l, u] = bg.get_value(sub.loc.id, t);
            
            l.serialize(out);
            u.serialize(out);
            
            unsigned char lb_byte = sub.lb ? 1 : 0;
            unsigned char ub_byte = sub.ub ? 1 : 0;
            out.write(reinterpret_cast<const char*>(&lb_byte), 1);
            out.write(reinterpret_cast<const char*>(&ub_byte), 1);
        }
    }

    void deserialize(std::ifstream& in, BackwardGraph& bg, TimeStamp t) {
        sub_intervals.clear();
        uint32_t count;
        in.read(reinterpret_cast<char*>(&count), sizeof(uint32_t));
        
        for (uint32_t i = 0; i < count; ++i) {
            DyadicRational l, u;
            l.deserialize(in);
            u.deserialize(in);
            
            unsigned char lb_byte, ub_byte;
            in.read(reinterpret_cast<char*>(&lb_byte), 1);
            in.read(reinterpret_cast<char*>(&ub_byte), 1);
            
            NodeID id = GLOBAL_LOC_ID.fetch_add(1, std::memory_order_relaxed);
            
            bg.set_value(id, t, l, u);
            
            SubInterval sub(id, lb_byte != 0, ub_byte != 0);
            sub.loc.id = id;
            sub_intervals.push_back(sub);
        }
        _backward = [](BackwardGraph&, TimeStamp){};
    }
};

/**
* F-переход вниз.
* Слияние нескольких интервалов в один.
* @param strict_merge
* true: склеивание только перекрывающихся интервалов.
* false: склеивание всех пересекающихся интервалов.
*/
inline DiffIntervalPtr merge_intervals(DiffIntervalPtr input, bool strict_merge) {
    if (input->sub_intervals.empty()) return std::make_shared<DiffInterval>();

    std::vector<SubInterval> sorted_subs = input->sub_intervals;

    std::sort(sorted_subs.begin(), sorted_subs.end(), [](const SubInterval& a, const SubInterval& b){
        auto [al, au] = AutoGradGraph::get_val(a.loc.id);
        auto [bl, bu] = AutoGradGraph::get_val(b.loc.id);
        if (al != bl) return al < bl;
        return au > bu; 
    });

    std::vector<SubInterval> merged;
    merged.push_back(sorted_subs[0]);

    for (size_t i = 1; i < sorted_subs.size(); ++i) {
        SubInterval& parent = merged.back();
        const SubInterval& child = sorted_subs[i];

        auto [pl, pu] = AutoGradGraph::get_val(parent.loc.id);
        auto [cl, cu] = AutoGradGraph::get_val(child.loc.id);

        bool should_merge = false;
        if (strict_merge) {
            bool l_ok = (pl < cl) || (pl == cl && (parent.lb || !child.lb));
            bool u_ok = (pu > cu) || (pu == cu && (parent.ub || !child.ub));
            should_merge = l_ok && u_ok;
        } else {
            if (cl < pu) should_merge = true;
            else if (cl == pu && (parent.ub || child.lb)) should_merge = true;
        }

        if (should_merge) {
            DyadicRational new_u = pu;
            bool new_ub = parent.ub;

            if (!strict_merge) {
                if (cu > pu) { new_u = cu; new_ub = child.ub; }
                else if (cu == pu && child.ub) new_ub = true;
                if (pl == cl && child.lb) parent.lb = true;
                
                parent.ub = new_ub;
                
                if (AutoGradGraph::active_backward_graph) {
                    AutoGradGraph::active_backward_graph->set_value(parent.loc.id, AutoGradGraph::active_time, pl, new_u);
                }
            }
            
            parent.loc.merge_history(child.loc);
            parent.loc.parents.insert(child.loc.id);
            
        } else {
            merged.push_back(child);
        }
    }

    auto out = std::make_shared<DiffInterval>(merged);
    DiffIntervalWeakPtr out_weak = out;

    out->_backward = [input, out_weak](BackwardGraph& bg, TimeStamp t) {
        if (auto out_node = out_weak.lock()) {
            for (const auto& out_sub : out_node->sub_intervals) {
                auto [gl, gu] = bg.get_gradient(out_sub.loc.id, t);
                if (gl == DyadicRational(0)) continue;
                
                auto [out_l, out_u] = bg.get_value(out_sub.loc.id, t);

                for (auto& in_sub : input->sub_intervals) {
                    auto [in_l, in_u] = bg.get_value(in_sub.loc.id, t);
                    
                    bool is_contained = (in_l >= out_l) && (in_u <= out_u);
                    if (is_contained) {
                        bg.add_gradient(in_sub.loc.id, t, gl, gu);
                    }
                }
            }
        }
    };
    AutoGradGraph::graph.push_back(out);
    return out;
}

inline DiffIntervalPtr operator+(DiffIntervalPtr a, DiffIntervalPtr b) {
    std::vector<SubInterval> new_subs;
    
    BackwardGraph* bg = AutoGradGraph::active_backward_graph;
    TimeStamp t = AutoGradGraph::active_time;

    for (const auto& sub_a : a->sub_intervals) {
        for (const auto& sub_b : b->sub_intervals) {
            auto [al, au] = bg->get_value(sub_a.loc.id, t);
            auto [bl, bu] = bg->get_value(sub_b.loc.id, t);
            
            DyadicRational l = al + bl;
            DyadicRational u = au + bu;
            
            new_subs.push_back(SubInterval(sub_a.loc.id, sub_b.loc.id, true, true));
            
            bg->set_value(new_subs.back().loc.id, t, l, u);
        }
    }
    
    auto out = std::make_shared<DiffInterval>(new_subs);
    DiffIntervalWeakPtr out_weak = out;

    out->_backward = [a, b, out_weak](BackwardGraph& bg_ctx, TimeStamp time) {
        if (auto out = out_weak.lock()) {
            for(const auto& sub_out : out->sub_intervals) {
                auto [gl, gu] = bg_ctx.get_gradient(sub_out.loc.id, time);
                if (gl == DyadicRational(0)) continue;
                
                for(auto& sub_a : a->sub_intervals) {
                    if (sub_out.loc.parents.count(sub_a.loc.id)) 
                        bg_ctx.add_gradient(sub_a.loc.id, time, gl, gu);
                }
                for(auto& sub_b : b->sub_intervals) {
                     if (sub_out.loc.parents.count(sub_b.loc.id)) 
                        bg_ctx.add_gradient(sub_b.loc.id, time, gl, gu);
                }
            }
        }
    };
    AutoGradGraph::graph.push_back(out); 
    return out;
}

inline DiffIntervalPtr operator*(DiffIntervalPtr a, DiffIntervalPtr b) {
    std::vector<SubInterval> new_subs;
    BackwardGraph* bg = AutoGradGraph::active_backward_graph;
    TimeStamp t = AutoGradGraph::active_time;

    for (const auto& sub_a : a->sub_intervals) {
        for (const auto& sub_b : b->sub_intervals) {
            auto [al, au] = bg->get_value(sub_a.loc.id, t);
            auto [bl, bu] = bg->get_value(sub_b.loc.id, t);

            DyadicRational p1 = al * bl;
            DyadicRational p2 = al * bu;
            DyadicRational p3 = au * bl;
            DyadicRational p4 = au * bu;

            DyadicRational min_val = std::min({p1, p2, p3, p4});
            DyadicRational max_val = std::max({p1, p2, p3, p4});

            new_subs.push_back(SubInterval(sub_a.loc.id, sub_b.loc.id, true, true));
            bg->set_value(new_subs.back().loc.id, t, min_val, max_val);
        }
    }
    
    auto out = std::make_shared<DiffInterval>(new_subs);
    DiffIntervalWeakPtr out_weak = out;

    out->_backward = [a, b, out_weak](BackwardGraph& bg_ctx, TimeStamp time) {
        if (auto out_node = out_weak.lock()) {
            for(const auto& sub_out : out_node->sub_intervals) {
                 auto [gl, gu] = bg_ctx.get_gradient(sub_out.loc.id, time);
                 if (gl == DyadicRational(0)) continue;

                 for(const auto& sub_a : a->sub_intervals) {
                     if(!sub_out.loc.parents.count(sub_a.loc.id)) continue;
                     
                     for(const auto& sub_b : b->sub_intervals) {
                         if (sub_out.loc.parents.count(sub_b.loc.id)) {
                             auto [bl, bu] = bg_ctx.get_value(sub_b.loc.id, time);
                             
                             DyadicRational grad_for_a = gl * bl; 
                             bg_ctx.add_gradient(sub_a.loc.id, time, grad_for_a, grad_for_a);
                         }
                     }
                 }
                 
                 for(const auto& sub_b : b->sub_intervals) {
                     if(!sub_out.loc.parents.count(sub_b.loc.id)) continue;
                     
                     for(const auto& sub_a : a->sub_intervals) {
                         if (sub_out.loc.parents.count(sub_a.loc.id)) {
                             auto [al, au] = bg_ctx.get_value(sub_a.loc.id, time);
                             DyadicRational grad_for_b = gl * al;
                             bg_ctx.add_gradient(sub_b.loc.id, time, grad_for_b, grad_for_b);
                         }
                     }
                 }
            }
        }
    };
    AutoGradGraph::graph.push_back(out);
    return out;
}

inline DiffIntervalPtr operator*(DiffIntervalPtr a, const DyadicRational& b) {
    auto b_ptr = std::make_shared<DiffInterval>(b);
    return a * b_ptr;
}
inline DiffIntervalPtr operator*(const DyadicRational& a, DiffIntervalPtr b) {
    auto a_ptr = std::make_shared<DiffInterval>(a);
    return a_ptr * b;
}

inline DiffIntervalPtr sum(const std::vector<DiffIntervalPtr>& intervals) {
    if (intervals.empty()) return std::make_shared<DiffInterval>(DyadicRational(0));
    DiffIntervalPtr total = intervals[0];
    for (size_t i = 1; i < intervals.size(); ++i) total = total + intervals[i];
    return total;
}