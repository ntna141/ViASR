set -eu
out="${1:?Set the output directory}"
mkdir -p "$out"
swiftc -swift-version 6 -O -whole-module-optimization -parse-as-library -package-name ViASR \
    -module-name ViASRInference -emit-module -emit-module-path "$out/ViASRInference.swiftmodule" \
    -emit-object -o "$out/ViASRInference.o" Sources/ViASRInference/*.swift
swiftc -swift-version 6 -O -whole-module-optimization -parse-as-library -package-name ViASR \
    -I "$out" Sources/ViASR2B/*.swift "$out/ViASRInference.o" Tools/Encoder/Fixed.swift Tools/Encoder/Overlap.swift Tools/Encoder/Profile.swift -o "$out/measure"
cp Sources/ViASR2B/silero_vad_16k.safetensors "$out/"

measure_width() {
    graph="$out/$1"
    if [ "$1" = 448 ]; then graph="$VIASR_MODEL"; fi
    /usr/bin/time -l "$out/measure" "$VIASR_MODEL" "$graph" "$VIASR_CLIPS" "$2" \
        > "$out/$1-$3.txt" 2> "$out/$1-$3.time"
}

measure_layout() {
    /usr/bin/time -l "$out/measure" "$out/$1" "$out/$1" "$VIASR_CLIPS" "$2" \
        > "$out/$1-${3:-$2}.txt" 2> "$out/$1-${3:-$2}.time"
}

case "${2:-fixed}" in
    merge)
        shift 2
        if [ "$#" -eq 0 ]; then set -- 16; fi
        for n in 8 "$@"; do
            measure_layout "$n" final
            measure_layout "$n" profile
            python3 Tools/Encoder/profile_shapes.py "$out/$n-profile.txt"
        done
        for n in "$@" 8; do
            measure_layout "$n" offline
            measure_layout "$n" final repeat
        done
        for n in 8 "$@"; do measure_layout "$n" preview; done
        for n in "$@"; do python3 Tools/Encoder/compare_layouts.py "$out" "$n"; done
        ;;
    fixed)
        for width in 128 160 448; do measure_width "$width" final first; done
        for width in 160 128 448; do measure_width "$width" preview preview; done
        for width in 448 160 128; do measure_width "$width" final repeat; done
        ;;
    overlap)
        measure_width 448 final baseline
        for seconds in 1 2 3; do measure_width 128 "$seconds" "overlap-$seconds"; done
        measure_width flex adaptive revision
        ;;
    profile)
        /usr/bin/time -l "$out/measure" "$VIASR_MODEL" "${VIASR_ENCODER:?Set the adaptive encoder directory}" "$VIASR_CLIPS" profile \
            > "$out/profile.tsv" 2> "$out/profile.time"
        python3 Tools/Encoder/profile_shapes.py "$out/profile.tsv"
        ;;
    *) exit 2 ;;
esac
