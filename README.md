# diamond-macro-routing

Projekt korzystający z **DIAMOND** (detektor artefaktów) oraz **MACRO** (szukanie tras łańcuchem Markowa). Do generowania obrazków używany jest `FLUX.1-schnell`. 
Całość (kroki 1–6), poza elementami dopisanymi później w [NOTES.md](NOTES.md) w sekcji `TODO`, była uruchomiona na **Google Colab na GPU A100** (zapisane wyniki w `outputs_colab/` pochodzą właśnie z tamtej wersji kodu, sprzed zmian z `TODO`). 
Flaga `--test-only` pozwala na przetestowanie wczytywania danych i walidacji tras. 

---

## Wymagania i instalacja

Do uruchomienia kodu potrzebne jest repozytorium **DIAMOND**, w tym wagi do detektora artefaktów które się tam znajdują. 

1. Instalacja paczek Pythona:
```bash
pip install -r requirements.txt
```
*(Na Colabie może być potrzebne zaktualizowanie `protobuf` przez `pip install --upgrade protobuf` i zrestartowanie sesji)*

2. Pobranie repo `DIAMOND` i wag detektora (`ad_pytorch_model.bin`):
Można to zrobić automatycznie skryptem:
```bash
python run_pipeline.py --setup-diamond
```
Domyślnie sklonuje `https://github.com/gmum/DIAMOND.git` obok tego folderu (albo można podać własną ścieżkę przez `--diamond-dir /path/to/DIAMOND` lub zmienną środowiskową `DIAMOND_DIR`).

3. Pobranie/zapisanie w cache modeli z Hugging Face (`nvidia/mit-b5` oraz `black-forest-labs/FLUX.1-schnell`):
```bash
export HF_TOKEN="token_huggingface"          # Linux / Mac
# $env:HF_TOKEN="token_huggingface"          # Windows (PowerShell)
python run_pipeline.py --cache-models
```

---

## Zawartość

```text
diamond-macro-routing/
├── run_pipeline.py                  # główny skrypt do setupu i odpalania kroków 1-8
├── requirements.txt                 # zależności Pythona
├── README.md                        # instalacja i uruchamianie
├── NOTES.md                         # założenia specyficzne dla tej implementacji oraz lista TODO
├── configs/
│   ├── step1_prompts.json           # 24 prompty i seedy do kroków 1-5
│   ├── custom_routes.json           # 10 ręcznie wybranych tras do kroku 4
│   └── validation_prompts.json      # 16 + 100 nowych promptów do kroku 6
├── slurm/
│   ├── run_all.sbatch               # zadanie Slurm dla całego pipeline'u (kroki 1-7)
│   └── run_step.sbatch              # zadanie Slurm dla pojedynczego kroku (1-8)
├── src/
│   ├── diamond_env.py               # wspólne stałe, podpinanie lokalnego DIAMOND i detektora
│   ├── helpers/
│   │   ├── io.py                    # wczytywanie i zapis JSON-ów, promptów i tras
│   │   ├── trajectory.py            # siatka poziomów szumu, pętla odszumiania, rewind i validate_route
│   │   ├── markov.py                # tabela Markowa, losowanie tras, aktualizacja wag i wykres
│   │   └── metrics.py               # detektor artefaktów, MAE, CLIP-T i ImageReward
│   ├── step1_flux_detector.py       # generowanie 24 obrazków w FLUX.1-schnell + maski błędów z detektora
│   ├── step2_trajectory_loop.py     # test zgodności 8 kroków odszumiania oraz test wariancji cofania
│   ├── step3_evaluator.py           # ocena trasy (16 promptów x 2 seedy = 32 obrazki) + cache na dysku
│   ├── step4_manual_routes.py       # sprawdzenie 10 tras z configs/custom_routes.json
│   ├── step5_markov_search.py       # szukanie tras tablicą Markowa (15 rund, 32 trasy, top 6)
│   ├── step6_validate_results.py    # walidacja top 5 na 16 promptach i najlepszej trasy na 100 promptach
│   ├── eval_variant_a.py            # Wariant A: metryki DIAMOND na obrazkach z kroku 6 (outputs/step7/)
│   └── eval_variant_b.py            # Wariant B: metryki (średnia +- std) na 4 zestawach seedów z DIAMOND
├── outputs/                         # folder na bieżące wyniki (pusty)
├── outputs_athena/                  # zarchiwizowane wyniki z Atheny
└── outputs_colab/                   # zarchiwizowane wyniki z Google Colab (sprzed zmian z TODO)
```

---

## Jak uruchomić

Testowo (bez GPU):
```bash
python run_pipeline.py --all --test-only
```

Pełne uruchomienie po kolei (na GPU):
```bash
python run_pipeline.py --step 1
python run_pipeline.py --step 2
python run_pipeline.py --step 3
python run_pipeline.py --step 4
python run_pipeline.py --step 5
python run_pipeline.py --step 6
```
Pełne uruchomienie naraz:
```bash
python run_pipeline.py --all
```
Wyniki zapisują się w folderze `outputs/step1` ... `outputs/step7`.

---

## Uruchomienie na PLGrid

Na węźle logowania należy przygotować środowisko oraz pobrać zależności i wagi modeli (węzły GPU nie mają dostępu do internetu). Ponieważ katalog domowy ma mały limit miejsca, dla `outputs` należy utworzyć osobny katalog na `tscratch` i podpiąć go symlinkiem:
```bash
mkdir -p /path/to/tscratch/diamond_macro_outputs
ln -s /path/to/tscratch/diamond_macro_outputs outputs
```
Właściwe obliczenia uruchamia się przez kolejkę zadań:

1. Przygotowanie środowiska i pobranie wag (jeśli `FLUX.1-schnell` lub `DIAMOND` są już na klastrze, można wskazać je przez `HF_HOME`, `FLUX_MODEL_PATH` lub `--diamond-dir`):
```bash
export HF_HOME="/path/to/huggingface"
# lub bezpośrednio ścieżka do modelu:
export FLUX_MODEL_PATH="/path/to/FLUX.1-schnell"

pip install -r requirements.txt open_clip_torch
python run_pipeline.py --setup-diamond
python run_pipeline.py --cache-models
python -c "import open_clip; open_clip.create_model_and_transforms('ViT-L-14', pretrained='laion2b_s32b_b82k')"
python run_pipeline.py --all --test-only
```

2. Wysłanie pełnego pipeline'u (partycję GPU można ustawić w `slurm/*.sbatch` lub przez `-p`):
```bash
sbatch -p <partition> slurm/run_all.sbatch
```

3. Wysłanie pojedynczego kroku (lub w kolejce `--qos=fast`):
```bash
sbatch -p <partition> slurm/run_step.sbatch 5
sbatch -p <partition> --qos=fast slurm/run_step.sbatch 5
```
Skrypty `slurm/*.sbatch` ustawiają tryb offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) oraz `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, a w razie użycia Condy obsługują zmienne `CONDA_SH` i `CONDA_ENV`. Kroki 5 i 6 zapisują wyniki pośrednie do `outputs/step3/route_cache.json` i `outputs/step6/step6_cache.json`, więc po wznowieniu nie trzeba liczyć wszystkiego od początku.

Jeśli wymagane jest podanie grantu, w plikach `slurm/*.sbatch` można dopisać `#SBATCH -A <grant_id>`.