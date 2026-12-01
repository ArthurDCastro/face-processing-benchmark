"""LaTeX tables and publication figures for the scientific report."""

import shutil
import subprocess
from math import ceil, floor, log10
from pathlib import Path
from tempfile import TemporaryDirectory

from _e2_results import sha256

DETECTORS = (
    ("viola_jones", "Viola–Jones"),
    ("hog_svm", "HOG + SVM"),
    ("yunet", "YuNet"),
    ("scrfd", "SCRFD"),
)
CONFIGS = (
    ("grabcut", "GrabCut"),
    ("grabcut_closed_form_matting", "GrabCut + CFM"),
    ("mbs", "MBS"),
    ("mbs_closed_form_matting", "MBS + CFM"),
    ("modnet", "MODNet"),
    ("birefnet_portrait", "BiRefNet Portrait"),
)
CONDITIONS = ("C0", "C1", "C2")
QUALITY = ("iou", "dice", "boundary_f1")
QUALITY_LABELS = ("IoU", "Dice", "BF1")


def display_groups(experiment):
    if experiment == "e1":
        return [(("cropping", key), name) for key, name in DETECTORS]
    conditions = CONDITIONS if experiment == "e3" else ("",)
    return [
        ((condition, key), name) for condition in conditions for key, name in CONFIGS
    ]


def archive_sources(table_dir, experiment, sources):
    archive = table_dir / "data" / "sources"
    archive.mkdir(parents=True, exist_ok=True)
    records = []
    for label, source in sources.items():
        relative = Path("data/sources") / f"{experiment}-{label}.csv"
        target = table_dir / relative
        digest = sha256(source)
        if source != target.resolve():
            shutil.copyfile(source, target)
        if sha256(target) != digest:
            raise ValueError(f"CSV alterado durante o relatório: {source}")
        records.append(
            {
                "label": label,
                "path": str(source),
                "sha256": digest,
                "table_link": relative.as_posix(),
            }
        )
    return records


def decimal(value, digits):
    if value is None:
        return "--"
    return f"{value:.{digits}f}".replace(".", ",")


def table(directory, experiment, groups, sources):
    if experiment == "e1":
        columns = (
            ("valid_images", r"Fotos\\válidas", 0, max),
            ("valid_inputs", r"Variantes\\válidas", 0, max),
            ("error_px", r"Erro médio\\(px)", 2, min),
            ("error_normalized", r"Erro médio\\normalizado", 4, min),
            ("success_pct", r"Sucesso\\(\%)", 2, max),
            ("inference_mean_ms", r"Inferência média\\(ms/variante)", 2, min),
            ("total_seconds", r"Tempo total\\(s)", 2, None),
            ("time_mean_ms", r"Tempo médio\\(ms/variante)", 2, min),
        )
        caption = "E1 — Centralização facial com Cropping."
        note = (
            "Erros e tempos de variantes válidas. O sucesso usa todas as variantes "
            "registradas com avaliação habilitada."
        )
        first_headers = ("Estratégia", "Detector")
    else:
        columns = (
            ("valid_images", r"Imagens\\válidas", 0, max),
            ("total_seconds", r"Tempo total\\(s)", 2, None),
            ("time_mean_ms", r"Tempo médio\\(ms/imagem)", 2, min),
            *(
                (key, name, 4, max)
                for key, name in zip(QUALITY, QUALITY_LABELS, strict=True)
            ),
        )
        caption = (
            "E2 — Remoção de fundo."
            if experiment == "e2"
            else "E3 — Efeito do pré-processamento na remoção de fundo."
        )
        note = (
            "Métricas da imagem completa. Tempo total é a soma dos tempos disponíveis "
            "das imagens válidas. CFM = Closed-Form Matting."
        )
        if experiment == "e3":
            note = note.replace(
                "da imagem completa", "do domínio completo de cada condição"
            )
        first_headers = (
            ("Condição", "Configuração") if experiment == "e3" else ("Configuração",)
        )

    layout = display_groups(experiment)
    best = {}
    for condition in dict.fromkeys(key[0] for key, _ in layout):
        for field, _, _, optimum in columns:
            values = [
                groups[key].get(field)
                for key, _ in layout
                if key[0] == condition and groups[key].get(field) is not None
            ]
            if optimum and values:
                best[condition, field] = optimum(values)

    data = [
        r"% Gerado automaticamente. Os argumentos são condição, grupo e campo.",
        r"\providecommand{\ResultValue}[3]{\csname result:#1:#2:#3\endcsname}",
        r"\providecommand{\ResultBest}[3]{\csname best:#1:#2:#3\endcsname}",
    ]
    for key, _ in layout:
        condition, name = key
        for field, _, digits, _ in columns:
            value = groups[key].get(field)
            cell = decimal(value, digits)
            flag = int(value is not None and value == best.get((condition, field)))
            macro = f"{condition}:{name}:{field}"
            data.extend(
                [
                    rf"\expandafter\def\csname result:{macro}\endcsname{{{cell}}}",
                    rf"\expandafter\def\csname best:{macro}\endcsname{{{flag}}}",
                ]
            )
    links = [
        rf"\href{{run:{item['table_link']}}}{{CSV {item['label']}}}" for item in sources
    ]
    data.append(r"\def\ResultSources{" + r"\quad ".join(links) + "}")
    (directory / "data" / f"{experiment}.tex").write_text(
        "\n".join(data) + "\n", encoding="utf-8"
    )

    path = directory / f"{experiment}.tex"
    if path.exists():
        return
    header = list(first_headers) + [
        rf"\makecell{{{title}}}" for _, title, _, _ in columns
    ]
    lines = [
        r"\documentclass{article}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{booktabs,multirow,makecell,graphicx}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\begin{document}",
        rf"\input{{data/{experiment}.tex}}",
        r"\newcommand{\ResultCell}[3]{%",
        r"  \ifnum\ResultBest{#1}{#2}{#3}=1 \textbf{\ResultValue{#1}{#2}{#3}}%",
        r"  \else\ResultValue{#1}{#2}{#3}\fi}",
        r"\begin{table}[ht]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{tab:{experiment}}}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{" + "l" * len(first_headers) + "r" * len(columns) + "}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    previous = None
    for (condition, name), title in layout:
        prefix = []
        if len(first_headers) == 2:
            if condition != previous and previous is not None:
                lines.append(r"\midrule")
            label = "Cropping" if experiment == "e1" else condition
            size = sum(key[0] == condition for key, _ in layout)
            prefix = [
                rf"\multirow{{{size}}}{{*}}{{{label}}}" if condition != previous else ""
            ]
        cells = [
            rf"\ResultCell{{{condition}}}{{{name}}}{{{field}}}" for field, *_ in columns
        ]
        lines.append(" & ".join([*prefix, title, *cells]) + r" \\")
        previous = condition
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            "}",
            r"\par\smallskip",
            rf"{{\footnotesize {note} \ResultSources\par}}",
            r"\end{table}",
            r"\end{document}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_latex(directory, experiments):
    engine = shutil.which("pdflatex")
    tectonic = shutil.which("tectonic") if not engine else None
    if not (engine or tectonic):
        raise ValueError("Instale pdflatex ou tectonic para verificar as tabelas")
    with TemporaryDirectory() as tmp:
        for experiment in experiments:
            source = f"{experiment}.tex"
            if engine:
                command = [
                    engine,
                    "-halt-on-error",
                    "-interaction=nonstopmode",
                    f"-output-directory={tmp}",
                    source,
                ]
            else:
                command = [tectonic, "--outdir", tmp, source]
            for _ in range(2 if engine else 1):
                result = subprocess.run(
                    command, cwd=directory, capture_output=True, text=True
                )
                if result.returncode:
                    raise ValueError(
                        f"Falha ao compilar {source}:\n{result.stdout}{result.stderr}"
                    )


def figures(directory, experiment, groups, analysis):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    def save(fig, name):
        for suffix in ("pdf", "png"):
            fig.savefig(
                directory / f"{experiment}_{name}.{suffix}",
                bbox_inches="tight",
                dpi=180,
            )
        plt.close(fig)

    def bars(axis, keys, labels, field, ylabel):
        values = [groups[key].get(field) for key in keys]
        axis.bar(
            range(len(values)),
            [float("nan") if v is None else v for v in values],
            color="#236c86",
        )
        axis.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        if all(value is None for value in values):
            axis.text(
                0.5, 0.5, "Dados indisponíveis", transform=axis.transAxes, ha="center"
            )

    def quality_performance():
        metrics = (
            (
                ("success_pct", "Taxa de sucesso"),
                ("error_px", "Erro médio (px)"),
                ("error_normalized", "Erro médio normalizado"),
            )
            if experiment == "e1"
            else tuple(zip(QUALITY, QUALITY_LABELS, strict=True))
        )
        families = []
        for key, name in DETECTORS if experiment == "e1" else CONFIGS:
            if experiment == "e1":
                variants = [(("cropping", key), True)]
            elif experiment == "e3":
                variants = [(("C0", key), False), (("C2", key), True)]
            elif key.endswith("_closed_form_matting"):
                continue
            elif key in ("grabcut", "mbs"):
                variants = [
                    (("", key), False),
                    (("", f"{key}_closed_form_matting"), True),
                ]
            else:
                variants = [(("", key), True)]
            families.append((name, variants))

        fig, axes = plt.subplots(
            1, 3, figsize=(14, 4.6), sharex=True, layout="constrained"
        )
        methods, times = {}, []
        uses_reference = False
        for axis, (metric, label) in zip(axes, metrics, strict=True):
            for index, ((name, variants), marker) in enumerate(
                zip(families, ("o", "s", "D", "^", "v", "P"))
            ):
                color = f"C{index}"
                points = []
                for key, filled in variants:
                    group = groups[key]
                    if experiment == "e2":
                        time_key = (
                            "scatter_mean_ms"
                            if metric == "iou"
                            else f"scatter_{metric}_mean_ms"
                        )
                        time, quality = (
                            group.get(time_key),
                            group.get(f"scatter_{metric}"),
                        )
                    else:
                        time, quality = group.get("time_mean_ms"), group.get(metric)
                    if experiment == "e3" and key[0] == "C0" and time is None:
                        time = group.get("time_e2_reference_mean_ms")
                        uses_reference |= time is not None and quality is not None
                    if time is None or quality is None:
                        continue
                    points.append((time, quality))
                    times.append(time)
                    axis.scatter(
                        time,
                        quality,
                        s=85,
                        marker=marker,
                        edgecolors=color,
                        facecolors=color if filled else "none",
                        linewidths=1.6,
                        zorder=3 if filled else 4,
                    )
                if points and index not in methods:
                    methods[index] = Line2D(
                        [],
                        [],
                        marker=marker,
                        color=color,
                        linestyle="none",
                        markersize=8,
                        label=name,
                    )
                if len(points) == 2:
                    x, y = zip(*points, strict=True)
                    axis.plot(x, y, color=color, alpha=0.5, linewidth=1.5, zorder=2)

            axis.set_ylabel(label)
            if experiment != "e1" or metric == "success_pct":
                ymax = 100 if experiment == "e1" else 1
                axis.set_ylim(-0.04 * ymax, 1.04 * ymax)
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=ymax))
            axis.grid(alpha=0.22)
            axis.set_axisbelow(True)
            if not axis.collections:
                axis.text(
                    0.5,
                    0.5,
                    "Dados indisponíveis",
                    transform=axis.transAxes,
                    ha="center",
                )

        if times and min(times) > 0:
            axes[0].set_xscale("log")
        axes[0].margins(x=0.12)
        fig.supxlabel(
            "Tempo médio das variantes válidas (ms/variante)"
            if experiment == "e1"
            else "Tempo médio total (ms/imagem)"
        )
        if methods:
            axes[-1].legend(
                handles=[methods[i] for i in sorted(methods)],
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
            )
            if experiment != "e1":
                labels = ("Sem CFM", "Com CFM ou método sem variante")
                if experiment == "e3":
                    labels = (
                        "C0 (tempos de referência do E2)" if uses_reference else "C0",
                        "C2",
                    )
                handles = [
                    Line2D(
                        [],
                        [],
                        marker="o",
                        color=".35",
                        linestyle="none",
                        markersize=8,
                        markerfacecolor=color,
                        label=label,
                    )
                    for color, label in zip(("none", ".35"), labels, strict=True)
                ]
                fig.get_layout_engine().set(rect=(0, 0, 1, 0.91))
                fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
        save(fig, "qualidade_desempenho")

    if experiment == "e1":
        keys, labels = zip(*display_groups(experiment), strict=True)
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
        specs = (
            ("error_px", "Erro médio (px)"),
            ("error_normalized", "Erro médio normalizado"),
            ("success_pct", "Sucesso (%)"),
            ("inference_mean_ms", "Inferência média (ms/variante)"),
            ("time_mean_ms", "Tempo médio (ms/variante)"),
            ("total_seconds", "Tempo total (s)"),
        )
        for axis, (field, label) in zip(axes.flat, specs, strict=True):
            bars(axis, keys, labels, field, label)
        save(fig, "detectores")
        quality_performance()
        return

    plotted_conditions = ("",) if experiment == "e2" else ("C0", "C2")
    fig, axes = plt.subplots(
        len(plotted_conditions),
        4,
        squeeze=False,
        figsize=(15, 3.8) if experiment == "e2" else (15, 7),
        layout="constrained",
    )
    e3_times = (
        [
            value
            for (condition, _), group in groups.items()
            if condition in plotted_conditions
            for field in ("time_mean_ms", "time_e2_reference_mean_ms")
            if (value := group.get(field)) is not None and value > 0
        ]
        if experiment == "e3"
        else []
    )
    lower = floor(log10(min(e3_times)) - 0.1) if e3_times else 0
    upper = ceil(log10(max(e3_times)) + 0.1) if e3_times else 1
    for condition, axes_row in zip(plotted_conditions, axes, strict=True):
        keys = [(condition, key) for key, _ in CONFIGS]
        labels = [label for _, label in CONFIGS]
        for axis, metric, label in zip(
            axes_row[:3], QUALITY, QUALITY_LABELS, strict=True
        ):
            bars(axis, keys, labels, metric, label)
            axis.set_ylim(0, 1)
            if condition:
                axis.set_title(condition)
        timing = axes_row[3]
        if experiment == "e2":
            bars(timing, keys, labels, "time_mean_ms", "Tempo médio (ms/imagem)")
            continue
        for field, marker, name in (
            ("time_mean_ms", "o", "Tempo do pipeline"),
            ("time_e2_reference_mean_ms", "D", "Referência E2"),
        ):
            points = [
                (index, value)
                for index, key in enumerate(keys)
                if (value := groups[key].get(field)) is not None and value > 0
            ]
            if points:
                x, y = zip(*points, strict=True)
                timing.scatter(x, y, marker=marker, s=58, label=name)
        timing.set(
            title=condition,
            ylabel="Tempo médio (ms/imagem)",
            yscale="log",
            ylim=(10.0**lower, 10.0**upper),
            xlim=(-0.6, len(keys) - 0.4),
        )
        timing.set_yticks(
            [10.0**power for power in range(lower, upper + 1)],
            [rf"$10^{{{power}}}$" for power in range(lower, upper + 1)],
        )
        timing.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        timing.grid(axis="y", alpha=0.25)
        if timing.collections:
            timing.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0))
        else:
            timing.text(
                0.5, 0.5, "Dados indisponíveis", transform=timing.transAxes, ha="center"
            )
    if experiment == "e3":
        fig.suptitle("Qualidade no domínio completo e tempo por condição")
    save(fig, "qualidade")

    quality_performance()
    if experiment == "e2":
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True, layout="constrained")
    stats = {
        (tuple(entry["left"]), tuple(entry["right"])): entry["metrics"]
        for entry in analysis["comparisons"]
    }
    for axis, metric, title in zip(
        axes,
        ("iou_common", "iou_full"),
        ("Região comum", "Domínio completo de cada condição"),
        strict=True,
    ):
        for pos, (key, _) in enumerate(CONFIGS):
            result = stats.get((("C0", key), ("C2", key)), {}).get(metric, {})
            mean = result.get("mean")
            if mean is None:
                continue
            if result.get("mean_ci95"):
                axis.hlines(pos, *result["mean_ci95"], color="C0")
            axis.plot(mean, pos, "o", color="C0")
            axis.annotate(
                f"n={result['photos']}",
                (mean, pos),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8,
            )
        if not axis.lines:
            axis.text(
                0.5, 0.5, "Sem pares válidos", transform=axis.transAxes, ha="center"
            )
        axis.axvline(0, color=".7", lw=1, zorder=0)
        axis.set(title=title, xlim=(-1, 1))
        axis.set_yticks(range(len(CONFIGS)), [name for _, name in CONFIGS])
    fig.suptitle("Diferença pareada de IoU (C2 − C0)")
    fig.supxlabel("Diferença média e IC de 95%")
    save(fig, "iou_pareado")
