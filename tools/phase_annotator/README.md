# Planner 阶段标注工具

这个工具不会修改 LeRobot 数据集。阶段标注单独写在 `--labels-dir`，适合在 `Cup_top_1216` 这种数据集副本上使用。

## 环境

使用一个能读取当前 Parquet 编码的环境（本数据集用 `pyarrow 26` 生成）：

```powershell
E:\X-Trainer\VTLAs\annotation-env\Scripts\python.exe
```

## 当前数据集配置

`phases.yaml` 已按 `Cup_top_1216` 设置：

- 任务：`Tighten the cup lid.`
- `observation.state[6]`：小于阈值表示夹爪闭合，大于阈值表示张开
- 4 个阶段固定使用文档中的 `grasp_incomplete`、`grasp_complete`、`release_continue`、`release_end`

## 命令

```powershell
$PY = "E:\X-Trainer\VTLAs\annotation-env\Scripts\python.exe"
$ROOT = "E:\X-Trainer\VTLAs\datasets\Cup_top_1216"
$LABELS = "E:\X-Trainer\VTLAs\datasets\Cup_top_1216_phase_labels"

& $PY tools/phase_annotator/phase_annotator.py --root $ROOT gripper-stats
& $PY tools/phase_annotator/phase_annotator.py --root $ROOT --labels-dir $LABELS init
& $PY tools/phase_annotator/phase_annotator.py --root $ROOT --labels-dir $LABELS verify
& $PY tools/phase_annotator/phase_annotator.py --root $ROOT export-inputs --out E:\X-Trainer\VTLAs\datasets\Cup_top_1216_astra_inputs
```

`export-inputs` 生成每条 episode 的 `request.json` 和 top/GelSight 拼图；Astra 输出可用 `import` 导入，只有通过审阅的条目才应该用 `export` 导出。


## 启动本机人工审阅

```powershell
& E:\X-Trainer\VTLAs\annotation-env\Scripts\python.exe tools/phase_annotator/phase_annotator.py `
  --root E:\X-Trainer\VTLAs\datasets\Cup_top_1216 `
  --labels-dir E:\X-Trainer\VTLAs\datasets\Cup_top_1216_phase_labels `
  serve --host 127.0.0.1 --port 8765
```

浏览器打开 `http://127.0.0.1:8765`。
