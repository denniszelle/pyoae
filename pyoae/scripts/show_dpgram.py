"""Script to show a DP gram

Run the following command from the project root directory to
plot all continuous DPOAE recordings in a specified directory:

    show_dpgram --d 'measurements'

Recordings of different probes (input channels), e.g., of both ears
measured simultaneously, are shown as separate curves.

Command-line arguments:
    --d: path to directory with multiple result files to be shown

"""

import argparse
import os

import matplotlib
from matplotlib import pyplot as plt
import numpy as np

from pyoae import files
from pyoae import pyoae_logger
from pyoae.dsp.cdsp import ContDpoaeResult

try:
    matplotlib.use('qtagg')
except ImportError:
    print('No Qt Bindings found. Using default backend instead.')


logger = pyoae_logger.get_pyoae_logger('PyOAE DPOAE Results')

PROBE_COLORS = ([0.8, 0, 0], [0, 0.3, 0.8], [0, 0.55, 0], [0.6, 0, 0.6])
"""Colors of the DP curves of different probes."""


def input_channel(result: ContDpoaeResult) -> int | None:
    """Input channel of a result, None for older files without it."""
    in_ch = result.recording['in_ch']
    # Loaded from the result file as a NumPy array.
    return None if in_ch is None else int(np.asarray(in_ch).item())


def group_by_probe(
    results: list[ContDpoaeResult],
) -> list[list[ContDpoaeResult]]:
    """Groups DPOAE results by the input channel they were recorded on.

    Results without input channel (older files) form one group.
    """
    groups: dict[int | None, list[ContDpoaeResult]] = {}
    for result in results:
        groups.setdefault(input_channel(result), []).append(result)
    return list(groups.values())


def probe_name(result: ContDpoaeResult) -> str:
    """Name of the probe of a result, given by its output channels."""
    out_ch = result.recording['out_ch']
    if out_ch is not None:
        # Unique channels in order; both primaries may share one channel.
        channels = list(dict.fromkeys(int(ch) for ch in np.atleast_1d(out_ch)))
        plural = 's' if len(channels) > 1 else ''
        return f'Output channel{plural} {"/".join(map(str, channels))}'
    return f'Input channel {input_channel(result)}'


def show_dp_gram(results: list[ContDpoaeResult], label: str = '') -> None:
    """Creates a DP gram from the list of DPOAE results.

    Shows one figure per level L2. Results of different probes are drawn
    as separate curves, each in its own color.
    """
    groups = group_by_probe(results)
    several_probes = len(groups) > 1

    ul2 = np.unique([result.recording['level2'] for result in results])
    for l2 in ul2:
        for i, group in enumerate(groups):
            selected = sorted(
                (r for r in group if r.recording['level2'] == l2),
                key=lambda r: r.recording['f2'],
            )
            if not selected:
                continue
            primary2_frequencies = np.array(
                [r.recording['f2'] for r in selected]
            )
            dp_levels = np.array([r.get_dpoae_level() for r in selected])
            noise_levels = np.array([r.get_noise_level() for r in selected])
            color = PROBE_COLORS[i % len(PROBE_COLORS)]
            name = probe_name(selected[0]) if several_probes else None
            plt.plot(
                primary2_frequencies*1E-3,
                dp_levels,
                marker='.',
                color=color,
                markersize=3,
                linewidth=0.5,
                label=name,
            )
            plt.plot(
                primary2_frequencies*1E-3,
                noise_levels,
                '-',
                marker='^',
                markersize=2,
                color=color if several_probes else 'k',
                linewidth=0.5,
                alpha=0.5 if several_probes else 1.0,
                label=f'{name}, noise' if name else None,
            )
        if several_probes:
            plt.legend(fontsize=8)
        plt.xlabel('f2 (kHz)')
        plt.ylabel('L_DP (dB SPL)')
        plt.yticks(np.arange(-50, 70, 10), minor=True)
        plt.ylim(-50, 60)
        plt.xticks(
            [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 10]
        )
        plt.xlim(0.2, 10.5)
        plt.grid(which='both')
        plt.xscale='log'
        plt.title(f'{label} Level2: {l2:.1f} dB SPL', fontsize=10)
        plt.tight_layout()
        plt.show()


def main(d: str = '') -> None:
    """Main function visualizing a cDP gram."""

    logger.info('Display DP gram from continuous DPOAE recordings.')

    _, d_name = os.path.split(d)
    logger.info('Directory name: %s', d_name)

    results = []
    if d:
        logger.info('Loading DPOAE files from %s.', d)
        # plot results from all cDPOAE measurement files in directory
        cdpoae_paths = files.find_npz_files(d, prefix='cdpoae')

        if cdpoae_paths:
            for p in cdpoae_paths:
                # logger.info('Loading DPOAE results from  %s.', p)
                cont_recording = files.load_cdpoae_recording(p)
                if cont_recording is None:
                    logger.error('Failed to load continuous DPOAE result.')
                else:
                    cdpoae_result = ContDpoaeResult(cont_recording)
                    results.append(cdpoae_result)

        logger.info('All DPOAE files from %s loaded.', d)

    if not results:
        logger.error('Failed to load continuous DPOAE result.')
        return

    show_dp_gram(results, label=d_name)


parser = argparse.ArgumentParser(description='PyOAE Cont. DP Gram')
parser.add_argument(
    '--d',
    default=argparse.SUPPRESS,
    type=str,
    help='Specify directory with CDPOAE recording files.'
)


def run_cli() -> None:
    """Run main with console arguments"""
    args = parser.parse_args()
    kwargs = vars(args)
    main(**kwargs)


if __name__ == "__main__":
    # Entry point for console module execution
    run_cli()
