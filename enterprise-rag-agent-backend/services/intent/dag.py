# -*- coding: utf-8 -*-
"""
DAG 构建与执行模块

【功能】
1. 构建显式的 DAG（有向无环图）
2. 拓扑排序确定执行顺序
3. 检测可并行执行的任务
4. 生成执行计划

【数据结构】
TaskNode:
    - id: 节点ID
    - task_type: 任务类型 (rag_query / tool_query / tool_action)
    - tool_name: 工具名称（如果是 tool）
    - query: 查询内容
    - params: 参数
    - dependencies: 依赖的节点ID列表
    - output_var: 输出变量名

DAG:
    - nodes: 节点列表
    - execution_layers: 执行层级（可并行的任务在同一层）
"""

from typing import List, Dict, Any, Optional, Set
from dataclasses import dataclass, field
from enum import Enum

from .models import SubTask, QueryType


class TaskStatus(Enum):
    """任务执行状态"""
    PENDING = "pending"      # 等待执行
    RUNNING = "running"      # 执行中
    COMPLETED = "completed"  # 已完成
    FAILED = "failed"        # 失败


@dataclass
class DAGNode:
    """
    DAG 节点
    
    【字段说明】
    - id: 节点唯一标识
    - task_type: 任务类型 (rag_query / tool_query / tool_action)
    - tool_name: 工具名称（如果是 tool 类任务）
    - query: 查询内容
    - params: 参数
    - dependencies: 依赖的节点ID列表
    - output_var: 输出变量名（供后续任务引用）
    - status: 执行状态
    - result: 执行结果
    """
    id: str
    task_type: str                      # rag_query / tool_query / tool_action
    tool_name: Optional[str] = None     # 工具名称
    query: str = ""                     # 查询内容
    params: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)  # 依赖的节点ID
    output_var: Optional[str] = None   # 输出变量名
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[Any] = None


@dataclass
class DAG:
    """
    有向无环图
    
    【字段说明】
    - nodes: 所有节点
    - execution_layers: 执行层级
      - 第一层：可并行执行的任务
      - 第二层：等待第一层完成后执行
      - 以此类推...
    """
    nodes: List[DAGNode] = field(default_factory=list)
    execution_layers: List[List[str]] = field(default_factory=list)  # [[T1, T2], [T3]]
    
    def get_node(self, node_id: str) -> Optional[DAGNode]:
        """根据 ID 获取节点"""
        for node in self.nodes:
            if node.id == node_id:
                return node
        return None
    
    def get_ready_nodes(self, completed_ids: Set[str]) -> List[DAGNode]:
        """获取已准备好执行的任务（依赖都已完成）"""
        ready = []
        for node in self.nodes:
            if node.status == TaskStatus.PENDING:
                if all(dep in completed_ids for dep in node.dependencies):
                    ready.append(node)
        return ready
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典（用于序列化）"""
        return {
            "nodes": [
                {
                    "id": n.id,
                    "task_type": n.task_type,
                    "tool_name": n.tool_name,
                    "query": n.query,
                    "params": n.params,
                    "dependencies": n.dependencies,
                    "output_var": n.output_var,
                    "status": n.status.value,
                }
                for n in self.nodes
            ],
            "execution_layers": self.execution_layers,
        }


# ==================== DAG 构建 ====================

def build_dag(sub_tasks: List[SubTask]) -> DAG:
    """
    从子任务列表构建 DAG
    
    【算法】
    1. 将 SubTask 转换为 DAGNode
    2. 拓扑排序确定执行层级
    3. 检测可并行执行的任务
    
    Args:
        sub_tasks: 子任务列表
    
    Returns:
        DAG
    """
    if not sub_tasks:
        return DAG()
    
    # 1. 转换节点
    nodes = []
    for st in sub_tasks:
        # 确定 task_type
        if st.route == "rag":
            task_type = "rag_query"
        elif st.tool_name in ("submit_leave_approval", "submit_reimbursement"):
            task_type = "tool_action"
        else:
            task_type = "tool_query"
        
        # 确定输出变量名
        output_var = _get_output_var(st)
        
        node = DAGNode(
            id=st.task_id,
            task_type=task_type,
            tool_name=st.tool_name,
            query=st.query,
            params=st.params,
            dependencies=list(st.depends_on),  # 复制列表
            output_var=output_var,
        )
        nodes.append(node)
    
    # 2. 拓扑排序确定执行层级
    execution_layers = _topological_sort(nodes)
    
    return DAG(nodes=nodes, execution_layers=execution_layers)


def _get_output_var(st: SubTask) -> Optional[str]:
    """根据工具名称确定输出变量名"""
    tool_to_var = {
        "query_leave_balance": "remaining_days",
        "query_attendance": "attendance_info",
        "query_salary": "salary_info",
        "query_employee_info": "employee_info",
        "get_approval_status": "approval_status",
    }
    return tool_to_var.get(st.tool_name)


# ==================== 拓扑排序 ====================

def _topological_sort(nodes: List[DAGNode]) -> List[List[str]]:
    """
    拓扑排序，生成执行层级
    
    【算法】Kahn 算法
    1. 找到所有入度为 0 的节点（无依赖）
    2. 将这些节点加入当前层
    3. 标记这些节点为已完成
    4. 减少依赖于已完成节点的入度
    5. 重复直到所有节点都被处理
    
    Returns:
        按层级分组的节点ID列表
        例如: [["T1", "T2"], ["T3"]] 表示 T1/T2 可并行，T3 等待
    """
    if not nodes:
        return []
    
    # 节点映射
    node_map = {n.id: n for n in nodes}
    
    # 计算入度：in_degree[node_id] = node_id 依赖于多少个节点
    in_degree = {n.id: len(n.dependencies) for n in nodes}
    
    # 层级列表
    layers = []
    processed: Set[str] = set()
    
    while len(processed) < len(nodes):
        # 找到入度为 0 的节点（无依赖，可以执行）
        current_layer = [
            node_id for node_id, degree in in_degree.items()
            if degree == 0 and node_id not in processed
        ]
        
        if not current_layer:
            # 检测到环（不应该发生）
            break
        
        layers.append(current_layer)
        processed.update(current_layer)
        
        # 对于每个刚完成的节点，减少依赖于它的节点的入度
        for completed_id in current_layer:
            for node_id, node in node_map.items():
                if node_id not in processed:
                    # 如果这个节点依赖于刚完成的节点
                    if completed_id in node.dependencies:
                        in_degree[node_id] -= 1
    
    return layers


# ==================== 执行计划生成 ====================

def generate_execution_plan(dag: DAG) -> Dict[str, Any]:
    """
    生成执行计划
    
    【返回结构】
    {
        "parallel_groups": [["T1", "T2"], ["T3"]],  # 可并行执行的任务
        "total_tasks": 3,
        "estimated_layers": 2,
    }
    
    Args:
        dag: DAG
    
    Returns:
        执行计划
    """
    return {
        "parallel_groups": dag.execution_layers,
        "total_tasks": len(dag.nodes),
        "estimated_layers": len(dag.execution_layers),
    }
