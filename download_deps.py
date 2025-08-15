#!/usr/bin/env python3

# PEP 723 metadata
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "huggingface-hub",
#   "nltk",
#   "argparse",
# ]
# ///

# 上面一段是 PEP 723 格式的脚本元数据，声明了脚本需要的 Python 版本和依项
"""
主要用于下载RAGFLOW本地运行所需的依赖：
1. 各种资源文件
2. NLTK数据包
3. Hugging Face模型
"""
from huggingface_hub import snapshot_download
from typing import Union
"""
导入 NLTK（Natural Language Toolkit）自然语言处理工具包

### 主要功能
1. 自然语言处理库：提供丰富的自然语言处理功能
2. 文本处理：包括分词、词性标注、命名实体识别等
3. 语料库：内置大量文本语料库和词汇资源
4. 机器学习：支持文本分类、情感分析等NLP任务
5. 教学研究：广泛用于NLP教学和研究领域

### 常见用途
1. 文本分析 - 对文本进行各种分析处理
2. 语言学研究 - 语言数据的处理和分析
3. 机器学习 - NLP相关的机器学习任务
4. 数据挖掘 - 从文本数据中提取有价值信息

### 使用步骤
1. 使用前需要先安装：pip install nltk，
2. 并且通常还需要下载相关的数据包才能正常使用其功能
for data in ['wordnet', 'punkt', 'punkt_tab']:
    print(f"Downloading nltk {data}...")
    nltk.download(data, download_dir=local_dir)
"""
import nltk
import os
import urllib.request
import argparse

def get_urls(use_china_mirrors=False) -> Union[str, list[str]]:
    if use_china_mirrors:
        return [
            # OpenSSL 库文件（amd64 和 arm64 版本）
            "http://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_amd64.deb",
            "http://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_arm64.deb",
            # Apache Tika 服务器 jar 包及其校验文件
            "https://repo.huaweicloud.com/repository/maven/org/apache/tika/tika-server-standard/3.0.0/tika-server-standard-3.0.0.jar",
            "https://repo.huaweicloud.com/repository/maven/org/apache/tika/tika-server-standard/3.0.0/tika-server-standard-3.0.0.jar.md5",
            # Tiktoken 编码文件
            "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
            # Chrome 浏览器及驱动程序（以列表形式提供，包含自定义文件名）
            ["https://registry.npmmirror.com/-/binary/chrome-for-testing/121.0.6167.85/linux64/chrome-linux64.zip", "chrome-linux64-121-0-6167-85"],
            ["https://registry.npmmirror.com/-/binary/chrome-for-testing/121.0.6167.85/linux64/chromedriver-linux64.zip", "chromedriver-linux64-121-0-6167-85"],
        ]
    else:
        return [
            "http://archive.ubuntu.com/ubuntu/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_amd64.deb",
            "http://ports.ubuntu.com/pool/main/o/openssl/libssl1.1_1.1.1f-1ubuntu2_arm64.deb",
            "https://repo1.maven.org/maven2/org/apache/tika/tika-server-standard/3.0.0/tika-server-standard-3.0.0.jar",
            "https://repo1.maven.org/maven2/org/apache/tika/tika-server-standard/3.0.0/tika-server-standard-3.0.0.jar.md5",
            "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
            ["https://storage.googleapis.com/chrome-for-testing-public/121.0.6167.85/linux64/chrome-linux64.zip", "chrome-linux64-121-0-6167-85"],
            ["https://storage.googleapis.com/chrome-for-testing-public/121.0.6167.85/linux64/chromedriver-linux64.zip", "chromedriver-linux64-121-0-6167-85"],
        ]

repos = [
    "InfiniFlow/text_concat_xgb_v1.0",
    "InfiniFlow/deepdoc",
    "InfiniFlow/huqie",
    "BAAI/bge-large-zh-v1.5",
    "maidalun1020/bce-embedding-base_v1",
]

def download_model(repo_id):
    local_dir = os.path.abspath(os.path.join("huggingface.co", repo_id))
    os.makedirs(local_dir, exist_ok=True)
    snapshot_download(repo_id=repo_id, local_dir=local_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Download dependencies with optional China mirror support')
    """
    1. '--china-mirrors'
        * 这是命令行参数的名称
        * 使用双横线 -- 表示这是一个长选项参数
        * 用户在命令行中使用时需要写成：--china-mirrors
        * action='store_true'
    2. 这指定了参数的行为方式
        * store_true 表示这是一个布尔标志参数
        * 当用户在命令行中提供了这个参数时，值为 True
        * 当用户没有提供这个参数时，值为 False（默认值）
    3. help='Use China-accessible mirrors for downloads'
        * 这是参数的帮助信息
        * 当用户运行 python download_deps.py --help 时会显示这个说明
    """
    parser.add_argument('--china-mirrors', action='store_true', help='Use China-accessible mirrors for downloads')
    args = parser.parse_args()
    
    urls = get_urls(args.china_mirrors)
    
    for url in urls:
        download_url = url[0] if isinstance(url, list) else url
        filename = url[1] if isinstance(url, list) else url.split("/")[-1]
        print(f"Downloading {filename} from {download_url}...")
        if not os.path.exists(filename):
            urllib.request.urlretrieve(download_url, filename)

    local_dir = os.path.abspath('nltk_data')
    for data in ['wordnet', 'punkt', 'punkt_tab']:
        print(f"Downloading nltk {data}...")
        nltk.download(data, download_dir=local_dir)

    for repo_id in repos:
        print(f"Downloading huggingface repo {repo_id}...")
        download_model(repo_id)
