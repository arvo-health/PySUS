#!/usr/bin/env bash

set -ex

poetry config virtualenvs.create false
export POETRY_INSTALLER_MAX_WORKERS=1
# keep in sync with the virtualenv version in poetry.lock
pip install virtualenv==20.27.1
poetry install --without geo
