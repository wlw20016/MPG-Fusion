# MPG

本仓库是论文相关的 MRI-PET 医学图像融合代码与数据展示仓库。目前项目正在整理开源中，现阶段先展示部分数据与已整理的基础工具代码，后续会陆续补充完整的训练、推理代码。


## 数据展示

### MRI-PET 数据分析

![Combined MRI-PET Analysis](image/Combined_MRI-PET_Analysis_cropped-1.png)

### 可视化分析

![PET Data Example](image/Fig11_Custom_Font_PET_cropped-1.png)


## 数据预处理

当前预处理脚本默认输入的 MRI/PET 图像对目录结构如下：

```text
MIF_train/
|-- mri/
`-- pet/
```

运行：

```bash
python prosecc_data.py
```

脚本会将 MRI/PET 图像对切分为 patch，过滤低对比度 patch，并保存为 HDF5 文件。生成文件默认保存在 `data/` 目录下，包含以下两个数据组：

- `mri_patchs`
- `pet_patchs`

默认参数：

- patch 大小：`128`
- 滑动步长：`128`
- 输出文件名：`MIF_train_imgsize_128_stride_128.h5`


评价脚本的输入输出路径和完整使用方式将在代码进一步整理后补充。

后续会补充完整的 `requirements.txt` 或环境配置文件。

## 后续计划

- [x] 添加数据展示图片
- [x] 开源数据预处理与评价工具代码
- [ ] 整理并开源训练代码
- [ ] 整理并开源推理代码
- [ ] 补充完整环境配置
- [ ] 补充论文引用信息和 BibTeX

## 引用

