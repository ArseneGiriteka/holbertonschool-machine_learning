# 1. Plotting

Code: [`math/plotting`](../math/plotting/) · Status and artifact link: [`LEARNING_INDEX.md`](../LEARNING_INDEX.md)

Playground: https://claude.ai/artifact/DQ4HxeHmVEC9ssCjafZeUE (source: [`playgrounds/01-plotting.html`](playgrounds/01-plotting.html))

## Learning objectives

The official list for this project, and where each one is covered.

| Objective | In these notes | In the playground |
|-----------|----------------|-------------------|
| What is a plot? | The one idea | Panel 1 |
| What is a scatter plot? A line graph? A bar graph? A histogram? | The one idea; files 0, 1, 4, 6 | Panels 1, 2, 3, 4, 5 |
| What is `matplotlib`? | Two ways to talk to matplotlib | The code box under each chart |
| How to plot data with `matplotlib` | File by file | The code box under each chart |
| How to label a plot | Files 1 to 4 | Panel 2 (labels switch) |
| How to scale an axis | `2-change_scale.py` | Panel 3 (linear/log switch) |
| How to plot multiple sets of data at the same time | `3-two.py`, `5-all_in_one.py` | Panel 3 |

## The one idea

A plot turns numbers into positions and lengths so the eye can compare them.
`matplotlib` is the Python library that draws them; `pyplot` (`plt`) is its
everyday interface.


A chart is an answer to a question about data. Choosing the chart type is
choosing the question:

| Question | Chart | Your file |
|----------|-------|-----------|
| How does y change as x moves? | Line | `0-line.py`, `2-change_scale.py`, `3-two.py` |
| How are two measurements related? | Scatter | `1-scatter.py` |
| How is one measurement spread out? | Histogram | `4-frequency.py` |
| How do categories compare, and what are they made of? | (Stacked) bar | `6-bars.py` |

The scale of an axis is part of the answer. A log axis shows *ratios*; a linear
axis shows *differences*.

## Two ways to talk to matplotlib

- **pyplot style** (`plt.plot`, `plt.xlabel`): pyplot remembers a "current"
  figure and axes, and each call changes the current one. Used in files 0 to 4 and 6.
- **Object style** (`ax.plot`, `ax.set_xlabel`): you hold each `Axes` yourself.
  Needed as soon as a figure has several plots. Used in file 5.

The names map directly: `plt.xlabel` ↔ `ax.set_xlabel`, `plt.xlim` ↔
`ax.set_xlim`, `plt.title` ↔ `ax.set_title`.

## File by file

Each section has a prediction question. Answer it before unfolding.

### `0-line.py`: a line

```python
y = np.arange(0, 11) ** 3
plt.plot(y, 'r-')
plt.xlim(0, 10)
```

**Predict:** only `y` is passed. What does matplotlib use for x?

<details><summary>Answer</summary>

The indices of `y`: 0, 1, ..., 10. That is why `xlim(0, 10)` fits exactly.
`'r-'` is a format string: colour (`r`, red) then line style (`-`, solid).
`"r--"` is red dashed, `"g-"` green solid.
</details>

### `1-scatter.py`: two related measurements

```python
mean = [69, 0]
cov = [[15, 8], [8, 15]]
x, y = np.random.multivariate_normal(mean, cov, 2000).T
y += 180
```

**Predict:** what does the cloud look like if both `8`s become `0`? `-8`? `14`?

<details><summary>Answer</summary>

The diagonal (`15`, `15`) is how spread out each variable is on its own. The
off-diagonal (`8`) is how much they move together. Dividing it by the spreads
gives the correlation: 8 / √(15 × 15) ≈ 0.53.

- `0`: no relation. A round cloud, no tilt.
- `-8`: same shape as now, tilted downward (taller would mean lighter).
- `14`: correlation ≈ 0.93. A thin cigar tilted upward; knowing height
  nearly tells you weight.

The value cannot exceed 15 here: that would mean a correlation above 1, and
numpy would complain that the matrix is not a valid covariance.
</details>

Other things in this file:

- `multivariate_normal(...)` returns shape `(2000, 2)`, one row per person.
  `.T` flips it to `(2, 2000)` so that `x, y = ...` unpacks the two columns.
- `np.random.seed(5)` makes the random data identical on every run.
- The mean of weight is `0` and `180` is added afterwards. Same result as a
  mean of `[69, 180]`.

This file comes back in project 16 (multivariate probability).

### `2-change_scale.py`: the log axis

```python
x = np.arange(0, 28651, 5730)
r = np.log(0.5)
t = 5730
y = np.exp((r / t) * x)
plt.yscale("log")
```

**Predict:** why is the curve a straight line?

<details><summary>Answer</summary>

`exp(ln(0.5) / 5730 × x)` is `0.5 ** (x / 5730)`: the fraction left after `x`
years when half disappears every 5730 years. The x values sit exactly one
half-life apart, so y is 1, ½, ¼, ⅛, ...

On a log axis, equal *ratios* take equal distance. Each step multiplies by ½,
so each step goes down by the same distance: a straight line. In symbols,
log(y) = (r / t) · x, which is linear in x.

This is the general rule: exponential growth or decay is straight on a log
axis, and the slope is the rate.
</details>

### `3-two.py`: two curves and a legend

```python
c14_decay, = plt.plot(x, y1, "r--", label="C-14")
ra226_decay, = plt.plot(x, y2, "g-", label="Ra-226")
plt.legend(handles=[c14_decay, ra226_decay])
```

**Predict:** what is the comma after `c14_decay` for?

<details><summary>Answer</summary>

`plt.plot` returns a *list* of line objects, because one call can draw several
lines. The comma unpacks the one-element list into the line itself. Without
it, `c14_decay` would be a list and `legend(handles=...)` would not accept it
properly.

Since each line already has a `label=`, a bare `plt.legend()` gives the same
result.
</details>

### `4-frequency.py`: a histogram

```python
plt.hist(student_grades, bins=range(0, 110, 10), edgecolor="black")
```

**Predict:** how many bins? Why 110 and not 100?

<details><summary>Answer</summary>

`bins` here is a list of *edges*: 0, 10, ..., 100. Eleven edges make ten bins.
`range` excludes its stop value, so stopping at 100 would lose the edge at 100
and the 90 to 100 bin with it.

Bin width is a choice, and it changes the story: too wide hides the shape, too
narrow shows noise.

One thing the plot hides: with seed 5, one of the 50 grades is 104.5. It is
above the last edge, and `hist` silently leaves out values outside the bins,
so the chart shows 49 students.
</details>

Histogram vs bar chart: a histogram shows how *one continuous* measurement is
distributed, so the bars touch and their order is fixed. A bar chart compares
*separate categories*, so the bars could be reordered.

### `5-all_in_one.py`: several plots in one figure

```python
ax1 = plt.subplot(3, 2, 1)
...
ax5 = plt.subplot(3, 2, (5, 6))
plt.tight_layout(rect=[0, 0, 1, 0.95])
```

**Predict:** what does `(5, 6)` do?

<details><summary>Answer</summary>

`subplot(3, 2, k)` means a grid of 3 rows and 2 columns, cell number `k`
counted row by row from 1. `(5, 6)` makes one plot spanning cells 5 to 6: the
whole bottom row.

`fig.suptitle` titles the whole figure. `rect=[0, 0, 1, 0.95]` tells
`tight_layout` to keep the top 5% free for it.
</details>

Two things to fix in this file:

- `ax3` has a log y-axis and then `ax3.set_ylim(0, 1)`. Log of 0 does not
  exist, so matplotlib warns and ignores the 0. Give a small positive lower
  limit, or set only the top.
- `ax1.set_title(label="", ...)` sets an empty title. It does nothing.

### `6-bars.py`: stacked bars

```python
fruit = np.random.randint(0, 20, (4, 3))
bottom = np.zeros(len(people))
for i in range(len(fruits)):
    plt.bar(x, fruit[i], width=bar_width, color=colors[i],
            label=fruits[i], bottom=bottom)
    bottom += fruit[i]
```

**Predict:** what happens without `bottom=bottom`?

<details><summary>Answer</summary>

Every fruit's bars would start from 0 and be drawn on top of each other. You
would see only parts of the taller ones, and the height would no longer mean
"total fruit".

`fruit` has shape `(4, 3)`: rows are fruits, columns are people. `bottom` is a
running total per person: each layer starts where the previous one ended.
</details>

`plt.xticks(x, people)` replaces the positions 0, 1, 2 with the names.

## Check yourself

You own this project when you can answer these without the code:

1. Someone gives you city populations over 200 years. Linear or log y-axis, and what does each one show?
2. You have exam scores for 300 students. Which chart, and what do you have to decide before drawing it?
3. Two variables have covariance 0. What does their scatter plot look like?
4. Why does a figure with four plots push you toward `ax.` methods instead of `plt.`?

## My recap

*To be written in my own words at the end of the project.*
