import os
import shutil
from datetime import datetime

import config


def get_experiment_time_str():
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def get_default_experiment_name():
    return f"exp_{get_experiment_time_str()}"


def backup_sources(path, path_src_backups="../experiment_srcs"):
    """Store .py files to the log directory"""
    source_directories = ["./", "./models/"]
    for source_directory in source_directories:
        store_directory = os.path.join(path_src_backups, path, f"r{config.continuations}", "src", source_directory)
        if not os.path.exists(store_directory):
            os.makedirs(store_directory)
        for filename in os.listdir(source_directory):
            if ".py" in filename:
                shutil.copy(os.path.join(source_directory, filename), os.path.join(store_directory, filename))

