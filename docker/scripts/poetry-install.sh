#!/usr/bin/env bash

set -ex

poetry config virtualenvs.create false
poetry config installer.parallel false
poetry install --without geo
