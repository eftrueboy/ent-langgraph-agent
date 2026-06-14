# -*- coding: utf-8 -*-
"""
NER Mesh 单元测试

测试覆盖：
1. 正则策略配置
2. NER 缓存
3. NER Mesh 主逻辑
4. 并行处理
"""
import pytest
import time
from unittest.mock import patch, MagicMock

# 测试数据
NAME_TEST_CASES = [
    # (query, expected_name, description)
    ("查张三", "张三", "动词+姓名"),
    ("查询张三", "张三", "查询+姓名"),
    ("张三请假", "张三", "姓名+动词"),
    ("张三的工资", "张三", "姓名+的+名词"),
    ("张三的考勤", "张三", "姓名+的+名词"),
    ("张三和李四谁的年假多", None, "多姓名-需要LLM"),
    ("今天张三请假了", "张三", "时间+姓名"),
    ("的张三", "张三", "的+姓名"),
    ("张三", "张三", "纯姓名"),
    ("帮我查张三", "张三", "帮我查+姓名"),
    ("王五请假", "王五", "另一姓名"),
]

REGEX_ONLY_CASES = [
    # 只用正则能处理的
    ("查张三", "张三"),
    ("张三请假", "张三"),
    ("张三", "张三"),
    ("张三的工资", "张三"),
]


# ==================== 配置测试 ====================

class TestNERConfig:
    """NER 配置测试"""
    
    def test_regex_strategies_loaded(self):
        """验证正则策略已加载"""
        from services.intent.nlu.ner_config import REGEX_STRATEGIES
        
        assert len(REGEX_STRATEGIES) > 0, "应该有至少一个正则策略"
        
        # 验证策略有必需字段
        for strategy in REGEX_STRATEGIES:
            assert hasattr(strategy, 'name'), "策略需要 name"
            assert hasattr(strategy, 'priority'), "策略需要 priority"
            assert hasattr(strategy, 'patterns'), "策略需要 patterns"
    
    def test_layer_configs(self):
        """验证层级配置"""
        from services.intent.nlu.ner_config import LAYER_CONFIGS
        
        assert "L1_REGEX" in LAYER_CONFIGS
        assert "L2_GLINER" in LAYER_CONFIGS
        assert "L3_LLM_4B" in LAYER_CONFIGS
        assert "L4_LLM_14B" in LAYER_CONFIGS
    
    def test_cache_config(self):
        """验证缓存配置"""
        from services.intent.nlu.ner_config import CACHE_CONFIG
        
        assert CACHE_CONFIG.max_size > 0
        assert CACHE_CONFIG.ttl_seconds > 0
    
    def test_stopwords_defined(self):
        """验证停用词已定义"""
        from services.intent.nlu.ner_config import NAME_STOPWORDS
        
        assert len(NAME_STOPWORDS) > 0
        assert "请假" in NAME_STOPWORDS or "查" in NAME_STOPWORDS


# ==================== 正则提取测试 ====================

class TestRegexExtraction:
    """正则提取测试"""
    
    def test_simple_name_extraction(self):
        """测试简单姓名提取"""
        from services.intent.nlu.ner_mesh import _regex_extract_name
        
        result = _regex_extract_name("查张三")
        assert result is not None
        assert result.text == "张三"
        assert result.layer.value == "regex"
    
    def test_name_with_suffix(self):
        """测试带后缀的姓名"""
        from services.intent.nlu.ner_mesh import _regex_extract_name
        
        result = _regex_extract_name("张三请假")
        assert result is not None
        assert result.text == "张三"
    
    def test_pure_name(self):
        """测试纯姓名"""
        from services.intent.nlu.ner_mesh import _regex_extract_name
        
        result = _regex_extract_name("李四")
        assert result is not None
        assert result.text == "李四"
    
    def test_no_name_in_query(self):
        """测试查询中无姓名"""
        from services.intent.nlu.ner_mesh import _regex_extract_name
        
        # 使用纯停用词
        result = _regex_extract_name("请假")
        assert result is None
        
        # 使用纯数字（不是人名）
        result = _regex_extract_name("12345")
        assert result is None
        
        # 使用英文
        result = _regex_extract_name("hello")
        assert result is None
    
    def test_invalid_patterns(self):
        """测试无效模式不提取"""
        from services.intent.nlu.ner_mesh import _regex_extract_name
        
        # 停用词
        result = _regex_extract_name("请假")
        assert result is None
        
        # 太长
        result = _regex_extract_name("张三的工资卡密码")
        # 可能提取到"张三"或None
    
    def test_all_regex_cases(self):
        """测试所有正则用例"""
        from services.intent.nlu.ner_mesh import _regex_extract_name
        
        for query, expected in REGEX_ONLY_CASES:
            result = _regex_extract_name(query)
            if expected:
                assert result is not None, f"'{query}' 应该提取到 '{expected}'"
                assert result.text == expected, f"'{query}' 应该提取到 '{expected}'，实际 '{result.text}'"
            else:
                # 不期望提取到姓名
                pass


# ==================== 缓存测试 ====================

class TestNERCache:
    """NER 缓存测试"""
    
    def test_cache_basic_operations(self):
        """测试缓存基本操作"""
        from services.intent.nlu.ner_cache import NERCache
        
        cache = NERCache(max_size=10, ttl_seconds=60)
        
        # 写入
        cache.set("key1", "value1")
        assert cache.get("key1") == "value1"
        
        # 读取
        assert cache.get("key1") == "value1"
        
        # 不存在的键
        assert cache.get("nonexistent") is None
    
    def test_cache_lru_eviction(self):
        """测试 LRU 淘汰"""
        from services.intent.nlu.ner_cache import NERCache
        
        cache = NERCache(max_size=3, ttl_seconds=60)
        
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        
        # 访问 a（a 变成最新）
        cache.get("a")
        
        # 添加新项，淘汰 b
        cache.set("d", 4)
        
        assert cache.get("a") == 1  # 应该存在
        assert cache.get("b") is None  # 已被淘汰
        assert cache.get("c") == 3  # 存在
        assert cache.get("d") == 4  # 存在
    
    def test_cache_stats(self):
        """测试缓存统计"""
        from services.intent.nlu.ner_cache import NERCache
        
        cache = NERCache(max_size=10, ttl_seconds=60)
        
        cache.set("key1", "value1")
        cache.get("key1")  # 命中
        cache.get("key1")  # 命中
        cache.get("nonexistent")  # 未命中
        
        stats = cache.get_stats()
        assert stats["hits"] == 2
        assert stats["misses"] == 1
        assert stats["size"] == 1
    
    def test_cache_clear(self):
        """测试清空缓存"""
        from services.intent.nlu.ner_cache import NERCache
        
        cache = NERCache(max_size=10, ttl_seconds=60)
        cache.set("key1", "value1")
        cache.set("key2", "value2")
        
        count = cache.clear()
        assert count == 2
        assert cache.get("key1") is None
    
    def test_global_cache(self):
        """测试全局缓存实例"""
        from services.intent.nlu.ner_cache import get_ner_cache, clear_ner_cache
        
        # 获取两次，应该是同一个实例
        cache1 = get_ner_cache()
        cache2 = get_ner_cache()
        assert cache1 is cache2
        
        # 清空
        clear_ner_cache()


# ==================== NER Mesh 主逻辑测试 ====================

class TestNERMesh:
    """NER Mesh 主逻辑测试"""
    
    def test_mesh_result_structure(self):
        """测试结果结构"""
        from services.intent.nlu.ner_mesh import NERMeshResult, NERResult, NERLayer
        
        result = NERMeshResult(query="查张三")
        result.final_name = "张三"
        result.final_score = 0.95
        result.used_layers = [NERLayer.REGEX]
        
        assert result.query == "查张三"
        assert result.final_name == "张三"
        assert result.final_score == 0.95
        assert NERLayer.REGEX in result.used_layers
    
    def test_mesh_to_dict(self):
        """测试序列化"""
        from services.intent.nlu.ner_mesh import NERMeshResult
        
        result = NERMeshResult(query="查张三")
        result.final_name = "张三"
        result.final_score = 0.95
        
        d = result.to_dict()
        assert d["query"] == "查张三"
        assert d["final_name"] == "张三"
        assert d["final_score"] == 0.95
    
    @patch('services.intent.nlu.ner_mesh.CACHE_CONFIG')
    def test_mesh_without_cache(self, mock_config):
        """测试不使用缓存"""
        mock_config.enabled = False
        
        from services.intent.nlu.ner_mesh import extract_person_mesh
        from services.intent.nlu.ner_cache import NERCache
        
        # 直接使用 L1
        result = extract_person_mesh("查张三", max_layers=1, use_cache=False)
        
        assert result.final_name == "张三"
        assert result.from_cache == False


# ==================== 并行处理测试 ====================

class TestParallelProcessing:
    """并行处理测试"""
    
    def test_parallel_import(self):
        """测试并行模块可导入"""
        from services.intent.nlu.ner_parallel import (
            extract_persons_batch,
            extract_persons_batch_parallel,
            extract_person_parallel,
        )
        
        assert callable(extract_persons_batch)
        assert callable(extract_persons_batch_parallel)
        assert callable(extract_person_parallel)
    
    def test_batch_processing(self):
        """测试批量处理"""
        from services.intent.nlu.ner_parallel import extract_persons_batch
        
        queries = ["查张三", "张三请假"]
        results = extract_persons_batch(queries, max_layers=1)
        
        assert len(results) == 2
        assert results[0].final_name == "张三"
        assert results[1].final_name == "张三"
    
    def test_parallel_batch(self):
        """测试并行批量处理"""
        from services.intent.nlu.ner_parallel import extract_persons_batch_parallel
        
        queries = ["查张三", "张三请假", "张三", "张三的工资"]
        results = extract_persons_batch_parallel(queries, max_layers=1)
        
        assert len(results) == 4
        for r in results:
            assert r.final_name is not None


# ==================== 集成测试 ====================

class TestNERIntegration:
    """NER 集成测试"""
    
    def test_end_to_end_regex_only(self):
        """端到端测试：只用正则"""
        from services.intent.nlu.ner_mesh import extract_person_mesh
        from services.intent.nlu.ner_cache import clear_ner_cache
        
        # 清空缓存
        clear_ner_cache()
        
        # 测试正则可处理的查询
        for query, expected in REGEX_ONLY_CASES:
            result = extract_person_mesh(query, max_layers=1)
            if expected:
                assert result.final_name == expected, f"'{query}' 应该提取到 '{expected}'"
    
    def test_cache_hit(self):
        """测试缓存命中"""
        from services.intent.nlu.ner_mesh import extract_person_mesh
        from services.intent.nlu.ner_cache import clear_ner_cache
        
        clear_ner_cache()
        
        # 第一次
        result1 = extract_person_mesh("查张三", max_layers=1)
        
        # 第二次（应该命中缓存）
        result2 = extract_person_mesh("查张三", max_layers=1)
        
        assert result2.from_cache == True
        assert result1.final_name == result2.final_name


# ==================== 运行测试 ====================

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
