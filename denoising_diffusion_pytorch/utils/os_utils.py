# -*- coding: utf-8 -*-

import os
import yaml
import json
import numpy as np
import torch
from natsort import natsorted
from PIL import Image
import glob
import cv2
import pickle

def get_path(d,target_ext = ".pcd"):

    """[summary]
    get file name of arbitrary directory

    Args:
        d (str): [description]. directory name
        target_ext (str, optional): [description]. Defaults to ".pcd".

    Returns:
        path_with_ext (str): [description].file name includes path
        f_name (str): [description].file name
    """
    path_with_ext = []
    f_name = []
    for filename in os.listdir(d):
        _, ext = os.path.splitext(filename.lower())
        if ext == target_ext:
            path_with_ext.append(os.path.join(d, filename))
            f_name.append(_)
    path_with_ext = natsorted(path_with_ext)
    f_name = natsorted(f_name)

    return path_with_ext,f_name

def get_folder_name(root_path):

    files = os.listdir(root_path)
    files_dir = [f for f in files if os.path.isdir(os.path.join(root_path, f))]
    files_dir = natsorted(files_dir)

    return files_dir


def create_folder(directory):

    """[summary]
    create folder if it does not exists
    Args:
        directory ([type]): [description]
    """

    #create save folder
    if not os.path.exists(directory):
        os.makedirs(directory)
        print("create_directory | {}{}{}".format(cstyle.GREEN,directory,cstyle.END))

def load_yaml(file_path):
    try:
        with open(file_path) as file:
            print("load")
            print(cstyle.GREEN+file_path+cstyle.END)
            data = yaml.safe_load(file.read())
    except:
        print("cant load .yaml file")
        print(file_path)

    return data

def save_yaml(data,save_path):
    with open(save_path, 'w') as file:
        yaml.dump(data, file)



def save_json(data,save_path):
    with open(save_path, mode="w") as f:
        json.dump(data, f, indent=8,cls=MyEncoder)


def load_json(load_path):
    with open(load_path) as f:
        data = json.load(f)
    return data

# GIFアニメーションを作成
class cstyle():
    BLACK     = '\033[30m'
    RED       = '\033[31m'
    GREEN     = '\033[32m'
    YELLOW    = '\033[33m'
    BLUE      = '\033[34m'
    PURPLE    = '\033[35m'
    CYAN      = '\033[36m'
    WHITE     = '\033[37m'
    END       = '\033[0m'
    BOLD      = '\038[1m'
    UNDERLINE = '\033[4m'
    INVISIBLE = '\033[08m'
    REVERCE   = '\033[07m'

class MyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return (obj.numpy()).tolist()
        else:
            return super(MyEncoder, self).default(obj)

class pickle_utils():
    def __init__(self):
        pass


    def save(self,dataset,save_path):
        with open(save_path,'wb') as f:
            pickle.dump(dataset, f)

    def load(self,load_path):
        with open(load_path, 'rb') as f:
            dataset = pickle.load(f)
        return dataset
