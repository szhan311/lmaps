#!/bin/bash
cd ./data/test-ffhq/
for file in *.png; do
    # Extract the number from the filename
    number=$(echo "$file" | grep -o '[0-9]\+')
    # Subtract 49000 to start from 0
    new_number=$((number - 49000))
    # Format with five-digit padding
    new_name=$(printf "%05d.png" "$new_number")
    # Rename the file
    mv "$file" "$new_name"
done