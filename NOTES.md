# Założenia implementacyjne i TODO

## Założenia specyficzne dla tej implementacji

Poniżej zestawiono parametry i rozwiązania przyjęte w kodzie, które nie były podane wprost w treści zadania ani w artykule MACRO:

- **Zestaw ruchów (`src/helpers/markov.py`):**
  Przyjęto ruchy do przodu `[1, 2, 3, 4]` oraz cofnięcia `[-1, -2, -3]`.
- **Próg zakończenia cofania (`rejoin_budget = 2`):**
  W `src/helpers/markov.py` przy 2 lub mniejszej liczbie pozostałych kroków budżetu cofanie jest wyłączone i trasa idzie już tylko do przodu. W `validate_route` (`src/helpers/trajectory.py`) ten warunek nie jest sprawdzany, więc w kroku 4 (ręcznie wybrane trasy) przechodzą również trasy, które cofają pod sam koniec.
- **Jak działa tabela Markowa i aktualizacja wag (`src/helpers/markov.py`, `src/step5_markov_search.py`):**
  Tabela to słownik w Pythonie, gdzie kluczem jest aktualna sytuacja `(poziom_szumu, pozostaly_budzet)`, a wartością prawdopodobieństwa (wagi) dla każdego z ruchów. Przykładowy wpis z tabeli:
  ```python
  # (poziom szumu = 6, pozostały budżet = 5) -> prawdopodobieństwa ruchów
  table[(6, 5)] = {1: 0.21, 2: 0.21, 3: 0.21, 4: 0.21, -1: 0.05, -2: 0.05, -3: 0.05}
  ```
  Na starcie każdy ruch do przodu ma wagę proporcjonalną do `1.0`, a każde cofnięcie do `0.25` (znormalizowane do sumy `1.0`). Podczas losowania trasy w każdym kroku wybierany jest losowo jeden z legalnych ruchów proporcjonalnie do jego wagi (zasady „najwyżej 3 cofnięcia” i „nigdy dwa pod rząd” pilnowane są osobno w trakcie losowania).
  W każdej z 15 rund losowane są 32 trasy (z ponownym losowaniem duplikatów), każda jest oceniana na 32 obrazkach (średni procent pikseli z artefaktami według detektora), a następnie sortowane są od najmniejszego wyniku i wybieranych jest 6 najlepszych unikalnych tras (`elites`).
  W pierwotnej wersji uruchamianej na Google Colab (`outputs_colab/`) wagi startowe wynosiły `1.0` dla ruchów do przodu i `0.25` dla cofnięć (bez normalizacji wierszy do sumy `1.0`), a po każdej rundzie wagi ruchów z 6 najlepszych tras zwiększano prosto o `+0.5` (również bez normalizacji). W bieżącej wersji kodu wagi dla 6 najlepszych tras wyliczane są funkcją `softmax` z parametrem `MACRO_BETA = 1.8`, łączone z poprzednią tabelą przez `smoothing` (`MACRO_SMOOTHING = 0.05`), a następnie każdy wiersz jest normalizowany z powrotem do prawdopodobieństw.
- **Dobór promptów i seedów (`step1`–`step6`):**
  - Krok 1–2: 24 prompty z ręcznie przypisanymi seedami; w krokach 3–5 do ewaluacji używany jest wycinek 16 promptów (`indeksy 6..21`) z dwoma seedami `seed` oraz `seed + 1000`.
  - Generator cofania (`rewind`) używa osobnego stałego seeda `seed + 100`.
  - Krok 6 używa stałych bazowych `base_seed = 7000` (walidacja top 5 na 16 promptach) oraz `base_seed + 1000 = 8000` (test końcowy na 100 promptach).
- **Powtarzalność obliczeń na GPU (`CUBLAS_WORKSPACE_CONFIG=:4096:8`):**
  Ustawienie dla karty graficznej Nvidii, które pilnuje, żeby powtórzone uruchomienie z tym samym seedem dawało dokładnie ten sam wynik (działa tylko na kartach Nvidii; na innych urządzeniach nie ma wpływu na działanie kodu).

---

## Plan na przyszłość (TODO)

- ~~**Ewaluacja Wariant A (`src/eval_variant_a.py`):**~~
  - ~~Skrypt liczący metryki z pracy DIAMOND na zapisanych obrazkach z kroku 6 (`outputs/step7/metrics_variant_a.txt`).~~
- **Poprawa zbieżności w kroku 5 (`src/step5_markov_search.py`):**
  - ~~Wykluczyć duplikaty tras przy wyborze `elites`.~~
  - ~~Zastąpić proste dodawanie `+0.5` aktualizacją z artykułu MACRO (wagi z funkcji `softmax` dla najlepszych tras, `smoothing` oraz normalizacja wierszy tabeli).~~
  - ~~W każdej rundzie unikać ponownego losowania już sprawdzonych tras.~~
  - Sprawdzić dodanie poprzedniego ruchu do klucza tabeli.
- **Pełna replika tabelek z pracy DIAMOND (`src/eval_variant_b.py` – Wariant B):**
  - ~~Napisać skrypt `src/eval_variant_b.py` (obsługa 4 zestawów seedów z `DIAMOND/datasets/`).~~
  - Uruchomić pełne porównanie na wszystkich modelach i liczbach kroków z pracy (`FLUX.1 [schnell]` – 4 kroki, `FLUX.1 [dev]` – 10 kroków, `FLUX.2 [dev]` – 30 kroków, `SDXL` – 30 kroków).
  - Przetestować wszystkie zbiory (`people`, `words`, `animals`) z obliczeniem `ImageReward` oraz `średnia ± std`.
