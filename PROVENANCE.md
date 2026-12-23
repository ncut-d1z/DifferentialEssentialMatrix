# 代码来源

从 Spherical-Flow-beats-RANSAC 的提交 `63cac045259ecc1939447cfd677b82bcc31e6a32` 复制以下三个文件，路径与内容均保留。下表给出可用 `git hash-object <文件>` 验证的 Git blob SHA-1。

| 文件 | Git blob |
|---|---|
| `spherical_flow/estimators/ma_2000.py` | `f12aa507527f950a7214d895443681e5f07e5d36` |
| `spherical_flow/domain/ma_2000.py` | `85cc4aa2091c76a31058495874fb14efea98fe83` |
| `tests/test_ma_2000_math.py` | `b7d7da9c94ff8341bb364783d1e55366f6b77c7d` |

实验使用原有四步求解、正逆距离投票及数值阈值。原工程的 Web 界面、适配器和其他算法不参与本实验。包初始化文件、透视观测适配、模拟程序、实验测试及输出均由本项目另行提供。

算法及实验依据为 Yi Ma, Jana Košecká, Shankar Sastry (2000), [Linear Differential Algorithm for Motion Recovery: A Geometric Approach](https://doi.org/10.1023/A:1008124507881), IJCV 36, 71–89, §2.4、§3、§3.1、§3.4、图 8 及注 3–4。
