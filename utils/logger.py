#!/usr/bin/python
# -*- coding:utf-8 -*-

import logging
import sys

def setlogger(path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logFormatter = logging.Formatter("%(asctime)s %(message)s", "%m-%d %H:%M:%S")

    
    fileHandler = logging.FileHandler(path, encoding='utf-8')
    fileHandler.setFormatter(logFormatter)
    logger.addHandler(fileHandler)

    
    consoleHandler = logging.StreamHandler(sys.stdout)
    consoleHandler.setFormatter(logFormatter)
    
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    logger.addHandler(consoleHandler)
