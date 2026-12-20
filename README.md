# FaceOSLab

Android 操作系统综合实验项目 · 2.3.7-apple

FaceOSLab 用手机前置摄像头采集人脸，在设备上完成检测、活体验证和身份比对。实验页可以切换推理进程、调整工作线程数，观察不同配置下的处理耗时和丢帧情况。

**首次运行前请先准备三个 ONNX 模型。** 仓库仅包含源码、构建工具和模型清单。缺少权重时，即使 APK 编译成功，也无法完成完整的人脸注册和识别流程。

[配置模型](#配置模型) · [构建与运行](#构建与运行) · [实验示例](#实验示例) · [源码导读](#源码导读)

## 配置模型

| 文件 | 用途 | 来源 |
| --- | --- | --- |
| `det_500m.onnx` | 人脸定位和关键点检测 | [InsightFace buffalo_sc](https://github.com/deepinsight/insightface/tree/master/model_zoo) |
| `w600k_mbf.onnx` | 提取 512 维特征，用于身份比对 | [InsightFace buffalo_sc](https://github.com/deepinsight/insightface/releases/tag/v0.7) |
| `minifasnet_v2.onnx` | 活体判断 | [Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) 的 2.7_80x80_MiniFASNetV2 权重导出版本 |

1. 将有权使用的三个文件放进工程根目录下的 `incoming_models` 文件夹。使用配套本地模型包时，将包内的 `incoming_models` 文件夹解压到与 `app` 同级的位置。
2. 在工程根目录打开 PowerShell，运行以下命令。

   ```powershell
   .\scripts\prepare_models.ps1
   ```

3. 确认三个文件均显示 `OK`。脚本会校验 SHA-256，并将缺少的模型复制到 `app/src/main/assets/models/`。也可以直接将三个文件复制到该目录，再对照[模型清单](app/src/main/assets/models/model-manifest.json)校验。

应用会核对文件内容。如果提示 `Hash mismatch`，先检查目标目录是否已有旧文件，脚本不会覆盖它们。自行使用[转换脚本](scripts/convert_minifasnet_to_onnx.py)导出的文件可能与原版字节不同，即便同名也可能无法加载。请使用与清单匹配的版本。

## 构建与运行

- 使用 Android Studio、JDK 17 和 Android SDK Platform 35。项目自带 Gradle 8.9 Wrapper，使用 Android Gradle Plugin 8.7.3。
- 建议使用带前置摄像头的 Android 8.0（API 26）或更高版本真机。Windows 下建议使用纯英文路径，例如 `D:\AndroidProjects\FaceOSLab`。

用 Android Studio 打开包含 `settings.gradle` 的目录，等待首次联网同步完成。选择设备并点击 **Run**。也可以在配置好 Android SDK 的 Windows 终端中构建调试包。

```powershell
.\gradlew.bat assembleDebug
```

macOS 和 Linux 可运行 `sh gradlew assembleDebug`。生成的安装包位于 `app/build/outputs/apk/debug/app-debug.apk`。

首次打开时允许相机权限。根据首页采集提示完成活体验证，出现“验证成功 · 可以注册”后，点击“填写资料并注册”，填写姓名并确认保存。在“人脸”页检查头像与档案，再回到首页进行身份比对。

## 实验示例

比较单进程与双进程时，先在“实验”页固定为 2 线程，并保持温控设置、光照和拍摄距离一致。关闭“双进程推理”，在首页持续采集 30 秒。随后开启该选项，等待服务连接，再采集 30 秒。

返回“实验”页查看“配置对照”，点击“导出 CSV 数据”保存结果。建议交换测试顺序再做一轮，记录设备温度和丢帧情况。双进程增加了跨进程通信开销，实际效果取决于设备和负载。

## 源码导读

Java 源码位于 [com.example.faceoslab](app/src/main/java/com/example/faceoslab)。

| 实验内容 | 相关类 | 实现要点 |
| --- | --- | --- |
| 线程调度 | `FrameDispatcher` | 固定线程池配合信号量。没有空闲许可时丢弃当前任务，限制待处理帧数。 |
| 进程间通信 | `RemoteInference`、`InferenceService` | 通过 Binder 传递只读文件描述符，由独立的 `:inference` 进程处理。 |
| 端侧推理 | `FaceModelPipeline`、`OnnxModelRegistry` | 加载并校验模型，组织检测、活体验证与特征提取。 |
| 档案管理 | `IdentityStore`、`TemplateVault` | 管理本地身份资料与人脸模板。 |
| 采集与性能 | `CaptureCoach`、`SmartPowerController`、`MetricsStore` | 提供采集建议、温控策略和实验统计。 |

## 使用边界

本项目用于课程实验。活体验证结果仅供实验观察，请勿用于实际门禁或支付认证。采集前请取得参与者同意，实验结束后清理个人档案。提交代码前检查截图、日志和导出数据，避免公开人脸、姓名及其他个人资料。

InsightFace 预训练模型有非商业研究用途限制。使用或分发模型前，请分别核对上游项目对代码和权重的授权条款。包含模型的 APK 也需要核对分发权限。
