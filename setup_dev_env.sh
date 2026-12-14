#!/bin/bash
set -e
echo "Setting up local editable environment..."
pip install -r requirements-dev.txt
pip install -e .
echo "Done!"
