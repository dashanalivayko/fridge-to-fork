# Dot-source before running notebooks on this machine: C: is full, so every cache goes to M:
$env:TEMP = 'M:\tmp'; $env:TMP = 'M:\tmp'
$env:PIP_CACHE_DIR = 'M:\pip-cache'
$env:FIFTYONE_DATASET_ZOO_DIR = 'M:\fiftyone\zoo'
$env:FIFTYONE_DEFAULT_DATASET_DIR = 'M:\fiftyone\datasets'
$env:FIFTYONE_DATABASE_DIR = 'M:\fiftyone\db'
$env:YOLO_CONFIG_DIR = 'M:\yolo-config'
$env:MPLCONFIGDIR = 'M:\mpl-config'
$env:JUPYTER_RUNTIME_DIR = 'M:\jupyter\runtime'
$env:IPYTHONDIR = 'M:\jupyter\ipython'
$env:TORCH_HOME = 'M:\torch-cache'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HOME = 'M:\hf-cache'
$env:npm_config_cache = 'M:\npm-cache'
$env:PLAYWRIGHT_BROWSERS_PATH = 'M:\pw-browsers'
$nodeDir = Get-ChildItem M:\tools -Directory -Filter 'node-v*' -ErrorAction SilentlyContinue | Select-Object -First 1
if ($nodeDir) { $env:PATH = "$($nodeDir.FullName);$env:PATH" }
foreach ($d in 'M:\tmp','M:\fiftyone\zoo','M:\fiftyone\datasets','M:\fiftyone\db','M:\yolo-config','M:\mpl-config','M:\jupyter\runtime','M:\jupyter\ipython','M:\torch-cache') {
    New-Item -ItemType Directory -Force $d | Out-Null
}
