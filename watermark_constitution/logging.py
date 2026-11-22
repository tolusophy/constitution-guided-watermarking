"""Small console helpers for constitution runs."""

import os
import sys


os.environ["FORCE_COLOR"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

try:
    from colorama import Back, Style, init as colorama_init

    colorama_init(autoreset=True, force_color=True, convert=True)
except (ImportError, TypeError):
    class Back:
        LIGHTRED_EX = "\033[101m"
        LIGHTBLUE_EX = "\033[104m"
        LIGHTGREEN_EX = "\033[102m"
        LIGHTYELLOW_EX = "\033[103m"

    class Style:
        RESET_ALL = "\033[0m"


def print_colored(text: str, color_bg: str = "", prefix: str = "") -> None:
    print(f"{color_bg}{prefix}{text}{Style.RESET_ALL}", flush=True)


def print_setup(text: str) -> None:
    print_colored(text, color_bg=Back.LIGHTGREEN_EX)


def print_section(text: str) -> None:
    print_colored(text, color_bg=Back.LIGHTBLUE_EX)


def print_warning(text: str) -> None:
    print_colored(text, color_bg=Back.LIGHTYELLOW_EX)

