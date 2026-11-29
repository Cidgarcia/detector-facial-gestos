# Detector Facial e de Gestos

Aplicação desktop em Python que usa a webcam para acompanhar pontos do rosto e das mãos e reconhecer gestos em tempo real. O OpenCV captura e exibe o vídeo. O MediaPipe processa as imagens no computador.

- `detector_completo.py` destaca os pontos do rosto e das mãos e reconhece gestos como joinha, sinal de paz, palma aberta e punho fechado.
- `detector_rosto.py` exibe apenas a malha facial, com até 478 pontos.

Os rótulos de expressão facial são heurísticas baseadas nos movimentos detectados no rosto. Os quadros da webcam são usados para a análise local e para exibir o vídeo na janela do programa.

## Como executar

Você precisa do Python, de uma webcam e de um ambiente com interface gráfica. A configuração foi testada com Python 3.12.

1. Na pasta do projeto, instale as dependências.

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Baixe os modelos do Google MediaPipe e salve-os na mesma pasta que os scripts, com os nomes abaixo.

   - [face_landmarker.task](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
   - [gesture_recognizer.task](https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task)

3. Execute o detector completo.

   ```bash
   python detector_completo.py
   ```

   Para abrir só a malha facial, execute `python detector_rosto.py`. Com a janela do vídeo selecionada, pressione `q` para sair.

## Como funciona

1. O OpenCV lê os quadros da webcam, espelha a imagem e converte as cores de BGR para RGB.
2. O Face Landmarker estima os pontos faciais. Na versão completa, as pontuações dos movimentos do rosto também alimentam os rótulos de expressão.
3. O Gesture Recognizer estima 21 pontos por mão e classifica o gesto. O OpenCV desenha os pontos, as conexões e os rótulos no vídeo.

[Documentação do Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [Documentação do Gesture Recognizer](https://developers.google.com/edge/mediapipe/solutions/vision/gesture_recognizer)
