# Data

The four datasets are public. Download them into `data/raw/` with the layout below.

| Dataset | Source | Files used |
|---|---|---|
| ProtoQA | https://github.com/iesl/protoqa-data | `protoqa-data/data/dev/dev.crowdsourced.jsonl` |
| CrowDEA | https://github.com/yukinobaba/crowdea | `crowdea/data/idea/<question>/idea.tsv` |
| #HashtagWars | SemEval-2017 Task 6, https://alt.qcri.org/semeval2017/task6/ | `hashtagwars/{trial_data,train_data,gold_data}/` (unzipped) |
| ANTIQUE | https://ciir.cs.umass.edu/downloads/Antique/ | `antique/antique-collection.txt`, `antique/antique-train-queries.txt` |

```
data/raw/
├── protoqa-data/        # git clone https://github.com/iesl/protoqa-data
├── crowdea/             # git clone https://github.com/yukinobaba/crowdea
├── hashtagwars/
│   ├── trial_data/
│   ├── train_data/
│   └── gold_data/
└── antique/
    ├── antique-collection.txt
    └── antique-train-queries.txt
```

`scripts/01_prepare_data.py` keeps the questions with at least 40 human answers
(52 from ProtoQA, 5 from CrowDEA, 101 from #HashtagWars and 30 from ANTIQUE).
