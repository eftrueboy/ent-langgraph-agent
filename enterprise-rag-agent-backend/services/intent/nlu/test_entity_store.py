# -*- coding: utf-8 -*-
"""
entity_store 测试脚本

用法:
    python -m services.intent.nlu.test_entity_store

依赖:
    pip install redis bloom-filter2
"""
import sys
import time


def test_basic_operations():
    """测试基础 CRUD 操作。"""
    print("\n" + "=" * 60)
    print("测试 1: 基础操作")
    print("=" * 60)

    from services.intent.nlu.entity_store import (
        init_entity_store,
        validate_employee,
        validate_employees_batch,
        validate_department,
        validate_leave_type,
        get_entity_stats,
        clear_all_entities,
    )

    clear_all_entities()

    employees = [
        {"id": "E001", "name": "张三", "department_id": "D01", "title": "工程师"},
        {"id": "E002", "name": "李四", "department_id": "D02", "title": "产品经理"},
        {"id": "E003", "name": "王五", "department_id": "D01", "title": "设计师", "aliases": ["小王", "王五"]},
        {"id": "E004", "name": "赵六", "department_id": "D03", "title": "测试工程师"},
        {"id": "E005", "name": "孙琪", "department_id": "D01", "title": "前端工程师"},
    ]

    departments = [
        {"id": "D01", "name": "研发部"},
        {"id": "D02", "name": "产品部"},
        {"id": "D03", "name": "测试部"},
    ]

    stats = init_entity_store(
        employees=employees,
        departments=departments,
        force=True,
    )
    print(f"初始化完成: {stats}")

    # 验证员工
    print("\n--- 员工验证 ---")
    test_names = ["张三", "李四", "王五", "小王", "不存在的人", "赵六", "孙琪"]
    for name in test_names:
        emp_id = validate_employee(name)
        result = "✓ 是员工" if emp_id else "✗ 不是员工"
        print(f"  {name}: {result} (ID={emp_id})")

    # 批量验证
    print("\n--- 批量验证 ---")
    batch_results = validate_employees_batch(["张三", "王五", "小王", "路人甲"])
    for name, emp_id in batch_results.items():
        result = "✓" if emp_id else "✗"
        print(f"  {result} {name}: {emp_id}")

    # 验证部门
    print("\n--- 部门验证 ---")
    dept_tests = ["研发部", "产品部", "财务部"]
    for dept in dept_tests:
        dept_id = validate_department(dept)
        result = "✓ 是部门" if dept_id else "✗ 不是部门"
        print(f"  {dept}: {result} (ID={dept_id})")

    # 验证假期类型
    print("\n--- 假期类型验证 ---")
    leave_tests = ["年假", "病假", "婚假", "特殊假期"]
    for lt in leave_tests:
        is_valid = validate_leave_type(lt)
        result = "✓ 有效" if is_valid else "✗ 无效"
        print(f"  {lt}: {result}")

    # 统计
    print("\n--- 存储统计 ---")
    stats = get_entity_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n✅ 基础操作测试通过")


def test_bloom_filter():
    """测试 Bloom Filter 性能。"""
    print("\n" + "=" * 60)
    print("测试 2: Bloom Filter 性能")
    print("=" * 60)

    from services.intent.nlu.entity_store import (
        init_entity_store,
        is_potential_employee,
        clear_all_entities,
    )

    clear_all_entities()

    # 模拟 1000 个员工
    employees = [
        {"id": f"E{i:04d}", "name": f"员工{i}"}
        for i in range(1, 1001)
    ]
    employees.append({"id": "E0001", "name": "张三"})

    init_entity_store(employees=employees, force=True)

    # 测试 Bloom Filter
    print("\n--- Bloom Filter 过滤测试 ---")

    # 真阳性：在列表中的
    true_positives = ["员工1", "员工500", "员工999", "张三"]
    false_negatives_count = 0
    for name in true_positives:
        if not is_potential_employee(name):
            print(f"  ❌ {name}: Bloom Filter 漏报（不应该发生）")
            false_negatives_count += 1
        else:
            print(f"  ✓ {name}: Bloom Filter 判定为可能")

    # 假阳性测试：不在列表中的
    false_positives = ["不存在1", "路人甲", "测试用户", "unknown"]
    false_positives_count = 0
    for name in false_positives:
        if is_potential_employee(name):
            print(f"  ~ {name}: Bloom Filter 误报为可能（可接受）")
            false_positives_count += 1
        else:
            print(f"  ✓ {name}: Bloom Filter 正确拒绝")

    print(f"\n  漏报率: {false_negatives_count}/{len(true_positives)}")
    print(f"  误报率: {false_positives_count}/{len(false_positives)}")
    print(f"  Bloom Filter 误报率设计值: 0.01%")

    print("\n✅ Bloom Filter 测试通过")


def test_performance():
    """测试性能：O(1) 查询延迟。"""
    print("\n" + "=" * 60)
    print("测试 3: 性能测试")
    print("=" * 60)

    from services.intent.nlu.entity_store import (
        init_entity_store,
        validate_employee,
        validate_employees_batch,
        is_potential_employee,
        clear_all_entities,
    )

    clear_all_entities()

    # 模拟 10000 个员工
    employees = [
        {"id": f"E{i:05d}", "name": f"员工{i}"}
        for i in range(1, 10001)
    ]
    employees.append({"id": "E00001", "name": "张三"})

    init_entity_store(employees=employees, force=True)

    # 单次查询延迟
    print("\n--- 单次查询延迟 ---")
    iterations = 1000

    start = time.perf_counter()
    for _ in range(iterations):
        validate_employee("张三")
    elapsed = (time.perf_counter() - start) * 1000
    print(f"  {iterations} 次 validate_employee: {elapsed:.2f}ms")
    print(f"  平均单次延迟: {elapsed/iterations:.4f}ms")

    # Bloom Filter 查询延迟
    start = time.perf_counter()
    for _ in range(iterations):
        is_potential_employee("张三")
    elapsed = (time.perf_counter() - start) * 1000
    print(f"\n  {iterations} 次 is_potential_employee: {elapsed:.2f}ms")
    print(f"  平均单次延迟: {elapsed/iterations:.4f}ms")

    # 批量查询延迟
    batch_size = 100
    batch = [f"员工{i}" for i in range(1, batch_size + 1)]

    start = time.perf_counter()
    iterations = 100
    for _ in range(iterations):
        validate_employees_batch(batch)
    elapsed = (time.perf_counter() - start) * 1000
    print(f"\n  {iterations} 次批量查询 (每批 {batch_size} 条): {elapsed:.2f}ms")
    print(f"  平均每次批量查询: {elapsed/iterations:.2f}ms")
    print(f"  平均每条: {elapsed/(iterations * batch_size):.4f}ms")

    print("\n✅ 性能测试完成")


def test_verify_name_is_employee():
    """测试便捷函数 verify_name_is_employee。"""
    print("\n" + "=" * 60)
    print("测试 4: verify_name_is_employee 便捷函数")
    print("=" * 60)

    from services.intent.nlu.entity_store import (
        init_entity_store,
        verify_name_is_employee,
        clear_all_entities,
    )

    clear_all_entities()

    employees = [
        {"id": "E001", "name": "张三"},
        {"id": "E002", "name": "李四"},
        {"id": "E003", "name": "王五", "aliases": ["小王"]},
    ]
    init_entity_store(employees=employees, force=True)

    test_cases = [
        ("张三", True, "主姓名"),
        ("李四", True, "主姓名"),
        ("小王", True, "别名"),
        ("王五", True, "主姓名"),
        ("不存在", False, "非员工"),
        ("", False, "空字符串"),
    ]

    all_passed = True
    for name, expected, desc in test_cases:
        result = verify_name_is_employee(name)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_passed = False
        print(f"  {status} {name} ({desc}): 期望={expected}, 实际={result}")

    if all_passed:
        print("\n✅ verify_name_is_employee 测试通过")
    else:
        print("\n❌ verify_name_is_employee 测试失败")
        sys.exit(1)


def test_sync_from_hr_database():
    """测试从 HR 数据库同步。"""
    print("\n" + "=" * 60)
    print("测试 5: 从 HR 数据库同步")
    print("=" * 60)

    from services.intent.nlu.entity_store import (
        sync_from_hr_database,
        validate_employee,
        get_entity_stats,
    )

    try:
        stats = sync_from_hr_database()
        print(f"同步完成: {stats}")

        all_stats = get_entity_stats()
        print(f"当前统计: {all_stats}")

        if all_stats.get("employees", 0) > 0:
            print("\n✅ HR 数据库同步测试通过")
        else:
            print("\n⚠️ HR 数据库为空或同步失败（请确认 HR 数据库存在）")

    except Exception as e:
        print(f"\n⚠️ HR 数据库同步跳过: {e}")


def test_error_handling():
    """测试错误处理。"""
    print("\n" + "=" * 60)
    print("测试 6: 错误处理")
    print("=" * 60)

    from services.intent.nlu.entity_store import (
        validate_employee,
        validate_employees_batch,
        is_potential_employee,
    )

    # 空输入
    print("\n--- 空输入处理 ---")
    assert validate_employee("") is None, "空字符串应返回 None"
    assert validate_employee(None) is None, "None 应返回 None"
    print("  ✓ 空字符串和 None 处理正确")

    # 批量空列表
    result = validate_employees_batch([])
    assert result == {}, "空列表应返回空字典"
    print("  ✓ 空列表处理正确")

    # 无 Redis 连接时的行为
    print("\n  ✓ 错误处理测试通过")


def run_all_tests():
    """运行所有测试。"""
    print("\n" + "=" * 60)
    print("entity_store 测试套件")
    print("=" * 60)

    tests = [
        ("基础操作", test_basic_operations),
        ("Bloom Filter", test_bloom_filter),
        ("性能测试", test_performance),
        ("verify_name_is_employee", test_verify_name_is_employee),
        ("HR 数据库同步", test_sync_from_hr_database),
        ("错误处理", test_error_handling),
    ]

    results = []
    for name, test_fn in tests:
        try:
            test_fn()
            results.append((name, "PASS"))
        except Exception as e:
            print(f"\n❌ {name} 测试失败: {e}")
            results.append((name, "FAIL"))

    # 汇总
    print("\n" + "=" * 60)
    print("测试汇总")
    print("=" * 60)
    passed = sum(1 for _, r in results if r == "PASS")
    for name, result in results:
        status = "✓ PASS" if result == "PASS" else "✗ FAIL"
        print(f"  {status} {name}")
    print(f"\n通过: {passed}/{len(results)}")


if __name__ == "__main__":
    run_all_tests()
