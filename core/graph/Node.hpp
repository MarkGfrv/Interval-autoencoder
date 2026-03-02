#pragma once
#include "../interval/Interval.hpp"
#include <vector>
#include <memory>

using NodeID = uint64_t;
using TimeStamp = uint64_t;

// Типы операций, которые записываются в граф вычислений.
enum class OpType { INPUT, PARAM, ADD, SUB, PAIRED_SUB, MUL, DIV, RELU, SIGMOID, TANH, ARCTAN, FISSION, FUSION, LOSS };

/**
 * @brief Структура для хранения данных о функциях потерь.
 * Хранит тип (0 = Recon, 1 = Width, 2 = Cover), эталон, вес компонента ошибки и индекс подинтервала, к которому применён этот Loss.
 */
struct LossMeta {
    int type;
    DyadicRational target;
    DyadicRational weight;
    size_t sub_idx;
};

/**
 * @brief Узел графа вычислений. Хранит:
 * 
 * - Уникальный идентификтор узла.
 * 
 * - Логическое время. Гарантируется, что время узла строго больше времени любого из его родителей.
 * 
 * - Тип операции, в результате которой появился данный узел.
 * 
 * - Список идентификаторов узлов-родителей.
 * 
 * - Значение интервала, вычисленное в ходе прямого прохода.
 * 
 * - Накопленный градиент.
 */
struct Node {
    NodeID id;
    TimeStamp time;
    OpType type;
    
    std::vector<NodeID> parents;
    
    MultiHInterval value;
    MultiHInterval grad;
    
    LossMeta loss_data;

    Node() : id(0), time(0), type(OpType::INPUT) {}
    
    Node(NodeID _id, TimeStamp _t, OpType _type, const std::vector<NodeID>& _parents, const MultiHInterval& _val, LossMeta _lm = {})
        : id(_id), time(_t), type(_type), parents(std::move(_parents)), value(std::move(_val)), 
        grad(value.create_zeros_filled_interval()), loss_data(std::move(_lm))
    {}

    /**
     * @brief Сериализация узла в бинарный поток.
     * Сохраняет следующие поля:
     * 
     * 1. ID узла в формате uint64.
     * 
     * 2. Логическое время в формате uint64.
     * 
     * 3. Тип операции.
     * 
     * 4. Количество родителей в формате size_t.
     * 
     * 5. Массив ID родителей.
     * 
     * 6. Значение (сериализованный объект Interval).
     * 
     * @param out Поток вывода.
     */
    void serialize(std::ofstream& out) const {
        out.write(reinterpret_cast<const char*>(&id), sizeof(id));
        out.write(reinterpret_cast<const char*>(&time), sizeof(time));
        out.write(reinterpret_cast<const char*>(&type), sizeof(type));
        size_t p_size = parents.size();
        out.write(reinterpret_cast<const char*>(&p_size), sizeof(p_size));
        if (p_size > 0) out.write(reinterpret_cast<const char*>(parents.data()), p_size * sizeof(NodeID));
        value.serialize(out);
    }
};