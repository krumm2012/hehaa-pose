# legacy

早期 HSV 球追踪链路(`main*.py`、`ball_tracker*.py`、`batch_process_videos.py`)及其专属测试/脚本，已从根目录归档。**不要作为新功能入口或架构依据**；当前入口是 `main_pipe.py`。

需要运行时从仓库根目录设置路径，例如:

```bash
PYTHONPATH=.:legacy "$TENNIS_PYTHON" legacy/main.py --help
PYTHONPATH=.:legacy:legacy/tests:legacy/scripts "$TENNIS_PYTHON" -m unittest test_roi_filtering
```

`ball_tracker_tracknet.py` 仍留在根目录(转换脚本依赖它)。归档前已确认活跃链路与快速回归没有引用这些文件。
