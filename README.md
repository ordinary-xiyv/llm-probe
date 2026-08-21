# llm-probe

面向 OpenAI Chat Completions 兼容接口的 LLM Endpoint 自动化探测与评测工具。

本工具按照 `dp-v4-pro-test.md` 中的开发方案实现，覆盖协议一致性、流式一致性、Usage、行为指纹、身份自报、工具/函数能力、档位保真、路径完整性、参数敏感性、质量与安全等维度，最终输出 JSON / Markdown / HTML 报告。

## 特性

- 多维评分：Protocol、Stream、Usage、Route、Network、Fingerprint、Capability、Tier、Diversity、Param
- 功能/智能指标与总风险分
- 网络性能采集：延迟、首包时间、吞吐、流式事件数
- Token 计费审计：基线成本、实际成本、缓存命中率
- 可扩展：YAML 探测模板 + 插件式判定函数
- 可打包为单文件可执行程序

## 快速开始

```bash
cd llm-probe
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

编辑 `config.yaml`，填入 endpoint 与 API key：

```yaml
endpoint:
  base_url: "https://tokens.lynxtoncloud.com/v1"
  api_key: "${API_KEY}"   # 通过环境变量传入
  model: "deepseek-v4-pro"
```

运行：

```bash
# 方式 1：通过环境变量传入 API Key（推荐）
export API_KEY=your-key
python -m llm_probe --config config.yaml

# 方式 2：直接在配置文件里硬编码 api_key（已注释说明）
python -m llm_probe --config config.yaml

# 方式 3：通过命令行覆盖（最方便切换不同模型/Key）
python -m llm_probe --config config.yaml \
    --api-key your-key \
    --base-url https://api.example.com/v1 \
    --model another-model \
    --probes protocol,stream,usage
```

或安装后直接运行命令：

```bash
llm-probe --config config.yaml
```

### 查看详细测试过程

加上 `-v` 参数可输出每次请求的详细信息，包括是否流式、参数、响应摘要等：

```bash
llm-probe --config config.yaml -v
```

输出示例：

```
[DEBUG] [probe=protocol-stream-basic run=0] REQUEST -> {'model': 'deepseek-v4-pro', 'stream': True, ...}
[DEBUG] HTTP POST https://api.example.com/v1/chat/completions stream=True
[DEBUG] [probe=protocol-stream-basic run=0] RESPONSE -> status=success latency=123ms ... stream_events=12
```

### 自动生成日志文件

每次运行都会自动在报告输出目录生成一份详细日志文件：`reports/probe-YYYYMMDD-HHMMSS.log`。日志精确到每个 Probe 的每次请求，包含请求参数、HTTP 调用、响应摘要、评分和 token 统计。也可通过 `--log-file` 指定路径：

```bash
llm-probe --config config.yaml --log-file /tmp/my-probe.log
```

## 测试

```bash
python -m pytest tests/ -v
```

## 打包为可执行文件

```bash
./build_executable.sh
```

打包完成后使用：

```bash
./dist/llm-probe --config config.yaml
```

## 项目结构

```
llm-probe/
├── config.yaml
├── pyproject.toml
├── build_executable.sh
├── llm_probe/
│   ├── cli.py
│   ├── client.py
│   ├── runner.py
│   ├── aggregator.py
│   ├── billing.py
│   ├── probe_loader.py
│   ├── resources.py
│   ├── evaluators/
│   ├── probes/          # YAML 探测模板
│   ├── reporter/
│   └── templates/       # 报告模板
└── tests/
```

## 扩展探测

1. 在 `llm_probe/probes/` 下新增或修改 YAML 文件
2. 在 `llm_probe/evaluators/` 中实现判定函数并通过 `@registry.register("name")` 注册
3. 在 `config.yaml` 的 `probes.enabled` 中启用对应分类
