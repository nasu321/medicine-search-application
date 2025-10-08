#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import argparse
import sys


sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# package version
# segmentation model for wound identification
from segmentation import wound_segmentation
# constant values
from constants import GREEN_COLOR_CODE
from constants import RED_COLOR_CODE
from constants import RESET_COLOR_CODE
# pwat evaluation function
from pwat import evaluate_PWAT_score

def parse_args ():

  description = ('deepskin library - '
    'Wound analysis using smartphone images'
  )

  # global software information
  parser = argparse.ArgumentParser(
    prog='deepskin',
    argument_default=None,
    add_help=True,
    prefix_chars='-',
    allow_abbrev=True,
    description=description,
  )

  # deepskin --version
  parser.add_argument(
    '--version', '-v',
    dest='version',
    required=False,
    action='store_true',
    default=False,
    help='Get the current version installed',
  )

  # input image filename
  parser.add_argument(
    '--input', '-i',
    dest='filepath',
    required=False,
    action='store',
    default=None,
    type=str,
    help=(
      "C:\\Users\\mohdn\\Downloads\\deepskin\\Cut (10).jpg"
    )
  )

  # deepskin --verbose
  parser.add_argument(
    '--verbose', '-w',
    dest='verbose',
    required=False,
    action='store_true',
    default=True,
    help='Enable/Disable the code logging',
  )

  # deepskin --mask
  parser.add_argument(
    '--mask', '-m',
    dest='mask',
    required=False,
    action='store_true',
    default=False,
    help=(
      'Evaluate the semantic segmentation mask using the Deepskin model; '
      'the resulting mask will be saved to a png file in the same location '
      'of the input file'
    )
  )

  # deepskin --pwat
  parser.add_argument(
    '--pwat', '-p',
    dest='pwat',
    required=False,
    action='store_true',
    default=False,
    help='Compute the PWAT score of the given wound-image',
  )

  # deepskin --weight
  parser.add_argument(
    '--weight', '-W',
    dest='weight',
    required=False,
    action='store',
    default=None,
    type=str,
    help='Path to the model weights file',
  )

  args = parser.parse_args()

  return args
