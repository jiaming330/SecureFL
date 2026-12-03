# SecureFL

SecureFL 是用于图像分类的加密联邦学习工作台。各站点在本地训练，用 CKKS 加密模型更新，协调端聚合密文，首个受信站点解密聚合结果。多站点训练使用双向 TLS，并在应用层用 ML-DSA-65 验证身份、ML-KEM-768 建立会话、AES-256-GCM 保护消息。

![密文聚合工作台](密文聚合.png)

## Windows 快速开始

1. 安装 64 位 Python 3.12，将仓库解压到可写目录。
2. 双击 **在线安装.cmd** 创建本地 CPU 虚拟环境并安装依赖。
3. 双击 **启动实机演示.cmd**，在浏览器里新建实验。首次试跑可选几何纹理样例和 2 轮训练。作业管理提供训练记录和模型下载。
4. 若要体验机构协作，先按下节准备 Fashion-MNIST，再双击 **一键打开双站点演练.cmd**。浏览器将打开中央端和两个机构站点。分别生成站点身份，在中央端登记并核对指纹。创建任务后，各站接收专属邀请、核对数据合同并同意参与。中央端启动监听后，在两站分别启动本站。

## 准备完整公开数据集

在仓库根目录使用安装好的环境运行下列命令。将最后的路径换成存放官方数据文件的本地目录。Fashion-MNIST、MNIST 和 KMNIST 各需要同一目录中的四个原始 IDX 压缩文件。CIFAR-10 需要包含 cifar-10-batches-py 子目录的父目录。脚本校验原始数据并生成工作台需要的 NPZ 和 JSON。

```powershell
.\.venv\Scripts\python.exe prepare_benchmark.py fashion_full "D:\datasets\fashion\raw"
```

其他数据集标识为 mnist_full、kmnist_full 和 cifar10_full。Fashion-MNIST 样例源自 [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)，数据许可见 [数据许可](benchmarks/Fashion-MNIST-LICENSE.txt)。

## 演练结果与验证

一台 Windows 电脑上的两个独立站点进程使用 Fashion-MNIST 和稀疏 CKKS + DEF，各训练 27,000 个样本。第 2 轮在 6,000 个验证样本中正确分类 4,980 个，验证准确率为 83.00%。每轮密文上传字节、每站通信计数与模型摘要见[实测记录](examples/two-site-result.json)。此记录覆盖单机多进程演练，跨物理主机部署需另行验收。

后量子应用层协议自检可运行：

```powershell
.\.venv\Scripts\python.exe verify_station_pq.py
```

[运行方式与部署](运行方式与部署.md) · [自有数据接入](数据集与多机构接入说明.md) · [项目许可](LICENSE)
