# 方案 C / D 落地

- [x] 工作流：Anima Turbo v1.2 与 Z-Image Base BF16 的文生图 / 改图
- [x] 启动配额：`COMFYUI_PACKS=anime|photo`，Wan 720p 共卡预留
- [x] 网关：模型 ID、默认分辨率、无图时 T2I→I2V
- [x] 客户端帮助文本、技能说明、TG 套餐按钮
- [x] 离线自检与 Go 测试，并提交
- [x] 方案 B 二次元检查点升到 WAI-Illustrious v17

# 方案 C / D 换成露骨搭配

- [x] 方案 C 默认生图改为 NoobAI-XL V-Pred 1.0（Euler + v-prediction），Anima 保留为可选包
- [x] 方案 D 默认生图改为 Chroma1-HD，仍走 720p / 52GiB；Z-Image 保留为可选包
- [x] 网关、启动配额、TG 文案、技能说明与 Go 套餐校验对齐
- [x] 离线自检与 Go 测试，并只提交这次更换
