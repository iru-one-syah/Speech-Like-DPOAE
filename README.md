# Speech-like DPOAE Demo

This repository provides a simple Python script for generating speech-derived primary stimuli and a predicted distortion-product (DP) reference. We used this approach in our study of perceptual priming and speech-like distortion product otoacoustic emissions (DPOAEs).

> Irwansyah, Otsuka, S., & Nakagawa, S. Perceptual priming and contralateral suppression of speech-like distortion product otoacoustic emissions. Manuscript in preparation.

## Stimulus generation

![Speech-like DPOAE stimulus generation](assets/Stimulus_Generation.png)

## Files

```text
Speech_Like_DPOAE_Demo.py
speech_reference.wav
functions_f0_shift.py
functions_filter.py
requirements.txt
assets/
    Stimulus_Generation.png
```

The Python script generates a figure and saves four WAV files in the `Speech_Like_DPOAE_WAV/` folder: pitch-adjusted speech, two primary stimuli and the predicted DP reference (for analysis only).

## Run the Python code

1. Download or clone this repository.
2. Install the required Python packages:

   ```bash
   pip install -r requirements.txt
   ```

3. Run `Speech_Like_DPOAE_Demo.py` in Thonny or Python.

## Stimulus parameters

- Sampling frequency: 44.1 kHz
- Target fundamental frequency: 120 Hz
- Fundamental filter bandwidth: 15 Hz
- Primary harmonics: 15th and 18th
- Predicted DP harmonic: 12th
- Primary-frequency ratio: 1.20

The parameters can be changed at the beginning of the script. The demo illustrates stimulus generation. Acoustic SPL calibration is not included.

## References and credits

- [Saiz-Alía et al. (2021)](https://doi.org/10.1523/ENEURO.0428-20.2021).
- [Steinebach and Reichenbach (2026)](https://doi.org/10.3389/fnins.2026.1756386).
- [Original speech-like DPOAE code](https://github.com/janna-stb/speechlike_dpoae_followup) (PSOLA and filter helpers).
- Speech synthesis: VOICEVOX:夜語トバリ.

Related demo: [Perceptual Priming](https://github.com/iru-one-syah/Perceptual-Priming).

## License

The original helper code is distributed under the MIT license (see [LICENSE](LICENSE)). The speech file is subject to the applicable VOICEVOX and voice-library terms.
