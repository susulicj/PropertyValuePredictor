# Predviđanje cena nekretnina u Pertu (Perth House Prices)

Projekat iz predmeta Mašinsko učenje. Cilj projekta je razvoj modela mašinskog učenja za predviđanje tržišnih cena nekretnina u Pertu, u Australiji, na osnovu karakteristika objekta, njegove lokacije i drugih dostupnih informacija.

Zadatak je formulisan kao problem regresije na javno dostupnom skupu podataka *Perth House Prices*. Ciljna promenljiva je cena nekretnine izražena u australijskim dolarima (AUD).

U okviru projekta sprovedena je analiza podataka, obrada nedostajućih i neispravnih vrednosti, enkodiranje kategorijskih obeležja, poređenje regresionih modela, optimizacija hiperparametara i ispitivanje uticaja selekcije obeležja na performanse modela.

## Rezultati

Skup podataka sadrži 33.656 nekretnina. Podeljen je na trening skup (80%) i test skup (20%), uz fiksirano seme `random_state=42`.

Za evaluaciju modela korišćena je srednja apsolutna greška (MAE), izražena u australijskim dolarima.

### Poređenje regresionih modela na test skupu

| Model | Test MAE (AUD) | Vreme obučavanja (s) |
|---|---:|---:|
| HistGradientBoosting | 75.069,00 | 1,98 |
| Stacking | 74.361,93 | 21,85 |

Stacking ostvaruje manju srednju apsolutnu grešku u odnosu na HistGradientBoosting, uz razliku od 707,07 AUD. Međutim, njegovo vreme obučavanja je približno 11 puta duže. HistGradientBoosting predstavlja vremenski efikasniju alternativu, dok Stacking ostvaruje nešto bolje rezultate na test skupu.

### Selekcija obeležja

Ispitivan je uticaj tri metode selekcije obeležja na performanse modela:

- **Embedded (LASSO)** – selekcija obeležja zasnovana na regularizaciji.
- **Wrapper (RFE)** – rekurzivna eliminacija obeležja.
- **Filter (SelectKBest)** – selekcija obeležja na osnovu statističkih kriterijuma.

| Metoda | Broj obeležja | MAE (AUD) | Vreme izvršavanja (s) |
|---|---:|---:|---:|
| Embedded (LASSO) | 14 | 80.105,69 | 1.142,80 |
| Wrapper (RFE) | 10 | 81.422,74 | 641,12 |
| Filter (SelectKBest) | 10 | 93.075,12 | 3.213,57 |

LASSO je ostvario najbolji rezultat među ispitivanim metodama selekcije obeležja, sa MAE od 80.105,69 AUD, koristeći 14 obeležja. RFE je zadržao 10 obeležja i ostvario nešto veću grešku, dok je SelectKBest imao najveću grešku i najduže vreme izvršavanja.

### Optimizacija hiperparametara

Za model HistGradientBoostingRegressor sprovedena je optimizacija hiperparametara korišćenjem RandomizedSearchCV i unakrsne validacije.

Najbolja pronađena konfiguracija:

- `learning_rate = 0.04`
- `max_iter = 600`
- `max_leaf_nodes = 127`
- `min_samples_leaf = 10`

Uz logaritamsku transformaciju ciljne promenljive, postignuta je srednja apsolutna greška (MAE) od **80.611,16 AUD** na unakrsnoj validaciji.

## Tehnologije

- Python
- Jupyter Notebook
- pandas
- NumPy
- scikit-learn
- matplotlib

## Skup podataka

Korišćen je javno dostupan skup podataka:

[Perth House Prices – Kaggle](https://www.kaggle.com/datasets/syuzai/perth-house-prices)

Originalni CSV fajl: `all_perth_310121.csv`.

Skup podataka sadrži informacije o nekretninama u Pertu, uključujući:

- `PRICE` – cena nekretnine (ciljna promenljiva)
- `SUBURB` – predgrađe
- `BEDROOMS` – broj spavaćih soba
- `BATHROOMS` – broj kupatila
- `GARAGE` – broj garažnih mesta
- `LAND_AREA` – površina zemljišta
- `FLOOR_AREA` – površina objekta
- `BUILD_YEAR` – godina izgradnje
- `CBD_DIST` – udaljenost od centralnog poslovnog distrikta
- `POSTCODE` – poštanski broj
- `LATITUDE` i `LONGITUDE` – geografske koordinate

Dodatna obeležja opisuju udaljenost i karakteristike najbližih škola i železničkih stanica.

## Pregled projekta bez pokretanja

Analiza podataka, eksperimenti, treniranje modela i evaluacija rezultata prikazani su u Jupyter Notebook svesci.

Sveska sadrži analizu podataka, vizualizacije, pripremu obeležja, poređenje regresionih modela, optimizaciju hiperparametara i analizu uticaja selekcije obeležja.

## Uputstvo za pokretanje

Za pokretanje projekta potrebni su Git i Python.

1. Preuzeti projekat i ući u njegov folder:

```bash
git clone [LINK_DO_REPOZITORIJUMA]
cd [NAZIV_PROJEKTA]
```

2. Preuzeti skup podataka sa [Kaggle-a](https://www.kaggle.com/datasets/syuzai/perth-house-prices), raspakovati ga i CSV fajl `all_perth_310121.csv` smestiti u odgovarajući folder projekta.

3. Kreirati virtuelno Python okruženje:

```bash
python -m venv .venv
```

4. Aktivirati okruženje i instalirati potrebne biblioteke:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

5. Pokrenuti Jupyter Lab:

```bash
jupyter lab
```

6. Otvoriti odgovarajuću `.ipynb` svesku i pokrenuti ćelije redom (**Run > Run All Cells**).