# ASH: shared knowledge for agents with different action spaces

Several LLM agents, each with its own task and its own actions, share what they
observe through a federated knowledge graph: each agent extracts typed facts
locally, and a server aligns names across agents, settles conflicts by the
relation's declared properties, and serves each agent the facts it needs.

Environments: AgentsNet (matching, vertex cover), ALFWorld (scout and executor) and
WebShop (searcher and buyer). Baselines: no sharing, one agent alone (solo), LLM
notes, StandardRAG and HippoRAG.

Code layout and design notes: `docs/CODE_NOTES.md`.

## Setup from scratch

Tested on Linux with Python 3.11. Every command below is run from the repository
root unless it says otherwise.

### 1. System tools

- **Python 3.11** (3.11 to 3.13 are allowed; 3.11 is what the runs use).
- **Java 11 or newer, with `javac`**: WebShop's search engine (pyserini, Lucene)
  needs it. Check with `javac -version`. If Java is installed but not found, set
  `JAVA_HOME`, for example `export JAVA_HOME=/usr/lib/jvm/java-25-openjdk`.
- **[Ollama](https://ollama.com)**: serves the embedding models, and a small model
  for local runs without a GPU.
- **A GPU with vLLM**, only for the full experiment runs (see step 6).

### 2. Python environment

Pick one of the two.

#### conda

```bash
conda create -n qmul python=3.11 -y
conda activate qmul
pip install -e ".[alfworld,webshop,plots,dev]"
```

#### .venv

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[alfworld,webshop,plots,dev]"
```

The scripts in `scripts/` find the environment by themselves, in this order:
`$PYTHON`, an active virtualenv, `./.venv`, then the conda env named by
`$CONDA_ENV` (default `qmul`).

Optional extras:

| Extra | For | Install |
| --- | --- | --- |
| `rag` | the StandardRAG and HippoRAG baselines | `pip install -e ".[rag]"` |
| `serve` | serving the agent model with vLLM (GPU machine only) | `pip install -e ".[serve]"` |

If `pip` fails while building `nmslib` (a pyserini dependency, compiled from
source), install pyserini on its own without it and retry:
`pip install pyserini==0.17.0 --no-deps`, then the command above again.

### 3. Data

**AgentsNet** needs nothing: the graphs download from the Hugging Face hub
(`disco-eth/AgentsNet`) on first use.

**ALFWorld** (about 2 GB):

```bash
export ALFWORLD_DATA=$HOME/.cache/alfworld
alfworld-download
```

The runs read `ALFWORLD_DATA`; `scripts/run_ladder.sh` sets it to
`~/.cache/alfworld` when it is unset. Add the `export` to your shell profile.

**WebShop** (1,000 products) is cloned into `~/.cache/webshop`. Its own
`setup.sh` installs old pinned packages, so run only its data steps:

```bash
git clone https://github.com/princeton-nlp/WebShop.git ~/.cache/webshop
cd ~/.cache/webshop
python -m spacy download en_core_web_sm
mkdir -p data && cd data
gdown https://drive.google.com/uc?id=1EgHdxQ_YxqIQlvvq5iKlCrkEKR6-j0Ib
gdown https://drive.google.com/uc?id=1IduG0xl544V_A_jv3tHXC0kyFi7PnyBu
gdown https://drive.google.com/uc?id=14Kb5SPBk_jfdLZ_CDBNitW98QLDlKR5O
cd ../search_engine
mkdir -p resources resources_100 resources_1k resources_100k indexes
python convert_product_file_format.py
./run_indexing.sh
cd -
```

The file IDs are the ones in WebShop's `setup.sh` (`-d small`). Another location
works too: pass `webshop.root=<path>`.

**Alignment test data** is in the repository (`data/alignment/`, with hashes in
`manifest.json`). It was exported from the paper runs with
`scripts/export_alignment_data.py`.

### 4. Models through Ollama

```bash
ollama pull nomic-embed-text
ollama pull mxbai-embed-large
ollama pull qwen2.5:7b
```

The two embedding models are compared in the alignment test; `qwen2.5:7b` is only
for local runs without vLLM.

### 5. API keys (optional)

Local models need no key. To use a hosted model, copy `.env.example` to `.env`,
fill in the key, and point a component at it, for example
`agent_llm.api_key_env=OPENAI_API_KEY`.

### 6. Check the setup

Every module has a self-test. These cover the parts that need no running model:

```bash
for m in ash.kg ash.agent ash.probes ash.retrieval ash.extractor ash.runner \
         ash.global_alignment.relations ash.global_alignment.concepts \
         ash.global_alignment.server ash.global_alignment.sharing \
         ash.global_alignment.lookup ash.global_alignment.ppr ash.global_alignment.typed_ppr \
         ash.text_notes.writer ash.text_notes.sharing ash.text_notes.facts \
         ash.rag_baseline.server ash.rag_baseline.sharing \
         ash.envs.agentsnet.tasks.matching ash.envs.agentsnet.tasks.vertex_cover \
         ash.envs.alfworld.multi ash.envs.alfworld.extractor \
         ash.envs.webshop.env ash.envs.webshop.extractor; do
  python -W ignore -m $m > /tmp/ash_check.log 2>&1 && echo "PASS $m" \
    || { echo "FAIL $m"; tail -5 /tmp/ash_check.log; }
done
```

The WebShop env test also runs against the real shop when `~/.cache/webshop`
exists, so it checks the WebShop install as well.

## Running

### One run

```bash
python ash/main.py datasets=webshop webshop.goal_index=500 \
    sharing.mode=global_alignment extractor.mode=rules
```

Settings are Hydra overrides on `ash/configs/config.yaml`; results go to
`outputs/v2/<time>/results.json`. `datasets=` is one of `agentsnet`, `alfworld`,
`webshop`.

### Locally, without a GPU

Point the agent (and, for `extractor.mode=llm`, the extractor) at Ollama:

```bash
python experiments/comparison_grid.py datasets=webshop "experiment.goals=[500,501]" \
    "experiment.arms=[none,global_alignment:rules]" experiment.out_dir=outputs/smoke/webshop \
    agent_llm.model=ollama/qwen2.5:7b agent_llm.api_base=http://localhost:11434 \
    agent_llm.num_ctx=8192
```

### On a GPU server, with vLLM

`scripts/with_vllm.sh` starts vLLM, runs a command, and stops vLLM again:

```bash
MODEL=Qwen/Qwen2.5-7B-Instruct GPU=0 bash scripts/with_vllm.sh \
    python experiments/comparison_grid.py datasets=alfworld "experiment.games=[0,1,2]"
```

The paper runs per research question are in `scripts/paper/` (`DRY_RUN=1` prints
the commands without running them).

### Alignment test

```bash
python experiments/alignment_test.py --dataset alfworld --level N3 \
    --model ollama/mxbai-embed-large
```

Levels add one kind of naming noise at a time: N0 none, N1 format, N2 joined or
split words, N3 paraphrases, N4 typos. `--help` lists every flag. Results go to
`outputs/alignment_test/`.

## Arms

An arm is a sharing mode with an option, used by `experiments/comparison_grid.py`:

| Arm | Shares |
| --- | --- |
| `none` | nothing |
| `solo` | one agent sees and does everything |
| `global_alignment:llm`, `global_alignment:rules` | typed facts from the LLM or the rules extractor |
| `global_alignment:llm:plain` | the same, with relation properties off |
| `text_notes` | LLM-written notes, searched with BM25 |
| `rag_baseline:standard`, `rag_baseline:hipporag` | raw observations, through StandardRAG or HippoRAG (needs the `rag` extra) |
