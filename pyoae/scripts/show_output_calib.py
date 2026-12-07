"""Script to show calibration data of output channels.

This script shows the results of a multi-tone calibration
of output channels with respect to a given input calibration.


Run the following command from the project root directory to start:

    show_output_calib --file '251015-190856_out_calib.json'

Command-line arguments:
    --file: path to output-calibration file to be shown,
      e.g., '251015-190856_out_calib.json', or 'recent' to show
      the most recent output calibration from the `measurements` folder

"""

import argparse
import os

import matplotlib

from pyoae import output_calib
from pyoae import files
from pyoae import pyoae_logger
from pyoae.calib_transfer import OutputCalibration

try:
    matplotlib.use('qtagg')
except ImportError:
    print('No Qt Bindings found. Using default backend instead.')


logger = pyoae_logger.get_pyoae_logger('PyOAE Output Calibration Data')

def main(file: str = '') -> None:
    """Main function showing results from a multi-tone measurement."""

    logger.info('Display of multi-tone output calibration results.')

    if file == 'recent':
        calib_dir = os.path.join(os.getcwd(), 'measurements')
        calib_id = files.find_recent_output_calib_id(calib_dir)
        if calib_id is None:
            logger.error('Stopping: No recent output calibration found.')
            return
        logger.info('Using most recent output calibration %s.', calib_id)
        file = os.path.join(calib_dir, calib_id + '_out_calib.json')

    if file:
        logger.info('Loading output calibration from  %s.', file)
        speaker_calib_data = files.load_output_calib(file)
        if speaker_calib_data['frequencies']:
            output_calib_fun = OutputCalibration(speaker_calib_data)
        else:
            output_calib_fun = None
    else:
        output_calib_fun = None

    if output_calib_fun is None:
        logger.error('Failed to load output calibration.')
        return
    output_calib.plot_result_file(output_calib_fun)


parser = argparse.ArgumentParser(description='PyOAE Multi-Tone Calibration Results')
parser.add_argument(
    '--file',
    default=argparse.SUPPRESS,
    type=str,
    help=(
        'Specify output calibration file, or "recent" to show '
        'the most recent output calibration.'
    )
)


def run_cli() -> None:
    """Run main with console arguments"""
    args = parser.parse_args()
    kwargs = vars(args)
    main(**kwargs)


if __name__ == "__main__":
    # Entry point for console module execution
    run_cli()
