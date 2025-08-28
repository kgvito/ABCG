"""

"""
import yaml


# !/usr/bin/env python
# -*- coding:utf-8 -*-
# @FileName  :parser.py

def parse_config_file(config_file: str) -> dict:
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config
