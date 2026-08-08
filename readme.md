# Metody DG dla równań dyfuzji z membranami Kedema–Kaczalskiego

Praca magisterska poświęcona analizie i implementacji metody Galerkina z nieciągłymi
elementami skończonymi (SIPG) dla zagadnień dyfuzji na obszarach podzielonych na
kompartymenty, sprzężonych przepuszczalnymi membranami (warunek transmisyjny
Kedema–Kaczalskiego).

## Zawartość pracy

- **Sformułowanie ciągłe** — dowód istnienia i jednoznaczności rozwiązania problemu
  dyfuzji z membranami (twierdzenie Laxa–Milgrama, naturalna norma energetyczna).
- **Sformułowanie strumieniowe i pierwotne DG** — wyprowadzenie metody SIPG poprzez
  lokalne sformułowanie strumieniowe, operatory liftingu, analizę błędu zgodności.
- **Analiza błędu** — dowód koercytywności formy dwuliniowej (z jawną stałą,
  niezależną od $h$) oraz lemat Céa udowodniony bezpośrednio dla nieciągłej formy
  $B_{sipg}$, prowadzący do oszacowania rzędu zbieżności $O(h^p)$.
- **Eksperymenty numeryczne** — weryfikacja tempa zbieżności w zależności od $h$
  i przepuszczalności membrany $\varepsilon$, analiza uwarunkowania macierzy układu.

## Implementacja

- [`FEniCSx`](https://fenicsproject.org/) 0.10.0.post2 (`dolfinx`) z backendem
  `PETSc` 3.19.6.
- Sztucznie skonstruowane rozwiązanie testowe (metoda rozwiązań produkowanych)
  z kontrolowanym skokiem na interfejsie membranowym.
- Skrypty do pomiaru błędu w normach $L^2$, $L^\infty$ oraz $\|\cdot\|_{sipg}$.

## Status

Praca w toku — rozdział eksperymentalny uzupełniany o dalsze testy zbieżności
w normie $\|\cdot\|_{sipg}$ oraz analizę lokalizacji błędu przy nieciągłości.

## Struktura repozytorium

```
.
├── thesis/       # źródła LaTeX pracy
├── src/          # implementacja metody w FEniCSx
└── experiments/  # skrypty i wyniki eksperymentów numerycznych
```

## Autor

Kuba — student matematyki, praca magisterska.