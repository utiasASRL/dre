#pragma once

#include <string>

#include <message_filters/subscriber.hpp>
#include <rclcpp/rclcpp.hpp>

namespace dre {

namespace detail {

// message_filters of ROS 2 Lyrical (Ubuntu 26.04) takes an rclcpp::QoS
template <typename Sub, typename Node>
auto subscribe(Sub & sub, Node * node, const std::string & topic, const rclcpp::QoS & qos, int)
    -> decltype(sub.subscribe(node, topic, qos))
{
    sub.subscribe(node, topic, qos);
}

// message_filters of ROS 2 Jazzy (Ubuntu 24.04) takes an rmw_qos_profile_t
template <typename Sub, typename Node>
void subscribe(Sub & sub, Node * node, const std::string & topic, const rclcpp::QoS & qos, long)
{
    sub.subscribe(node, topic, qos.get_rmw_qos_profile());
}

}  // namespace detail

// Subscribes a message_filters subscriber with the default QoS (reliable, volatile) and the given queue depth
template <typename Sub, typename Node>
void subscribe(Sub & sub, Node * node, const std::string & topic, size_t depth = 10)
{
    detail::subscribe(sub, node, topic, rclcpp::QoS(depth), 0);
}

}  // namespace dre
