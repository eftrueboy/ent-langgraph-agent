import sys
from constants import SEPARATOR_LENGTH


def print_separator():
    """打印分隔线"""
    print("=" * SEPARATOR_LENGTH)
    sys.stdout.flush()


def log_flush():
    """强制刷新输出缓冲区"""
    sys.stdout.flush()
