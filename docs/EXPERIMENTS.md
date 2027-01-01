# Experiments

What each folder under `experiments/` is for. Commands are in [`RUNNING.md`](RUNNING.md).

## Prostate (`experiments/prostate/`)

| Folder | What it defines | In the paper |
|--------|-----------------|--------------|
| `search/tpe/` → `bapmos/` | BAP-MOS (SAM), TPE search | Main table |
| `search/medsam/` → `bapmos/medsam/` | BAP-MOS (MedSAM) | Main table |
| `search/{random,greedy,heuristic}/` | Other search strategies, same 5-D space | Search-strategy comparison |
| `baselines/sam_box/` | SAM with box prompts | Main table (SAM row) |
| `baselines/sam_points/` | SAM with point prompts | Run alongside the fixed schedules |
| `prompt_schedules/box_point/` | Box:Point = 10/90, 50/50, 90/10 | Fixed-schedule table |
| `prompt_schedules/boxpoint_box_point/` | Box:Point:Both = 1:1:1, 1:5:1, 2:3:5, 5:1:1 | Fixed-schedule table |
| `policies/` | UCB1 global and per organ, ε-greedy, ε-decay | Adaptive policy variants |
| `ablations/` | Controls and ablations of BAP-MOS | See [`ABLATIONS.md`](ABLATIONS.md) |

U-Net, nnU-Net and MedSAM have no config here, their settings are on the command line
([`RUNNING.md`](RUNNING.md)). The SAM baselines, fixed schedules and policies use CE + Dice loss and a
fixed 20 px ring, and the policies use negated MSD as reward; see
[`experiments/prostate/prompt_schedules/README.md`](../experiments/prostate/prompt_schedules/README.md).

## Bladder (`experiments/bladder/`)

| Folder | What it defines | In the paper |
|--------|-----------------|--------------|
| `search/medsam/` → `bapmos/medsam/` | BAP-MOS (MedSAM) | PFUS1 table |
| `search/sam/` → `bapmos/sam/` | BAP-MOS (SAM) | Additional experiment, not reported in the paper |
| `baselines/sam_box/`, `baselines/sam_points/` | SAM with box or point prompts | Additional experiments, not reported in the paper |
| `ablations/{sam,medsam}/` | BAP-MOS with the settings of the ablation runs | See [`ABLATIONS.md`](ABLATIONS.md) |

The FPN row of the PFUS1 table is quoted from García et al. (2024) and is not reproduced here.
Bladder has no search-strategy comparison and no policy experiments.

Protocol details and the two loops: [`INNER_OUTER_LOOP.md`](INNER_OUTER_LOOP.md). Search
methods: [`SEARCH_METHODS.md`](SEARCH_METHODS.md).
