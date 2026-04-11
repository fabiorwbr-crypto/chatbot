import torch
from torch import nn
from torch.optim import SGD

from src.modelo import RegressaoLinearSimples


def executar_treino():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU (CUDA) nao detectada. Verifique driver NVIDIA, CUDA e versao do PyTorch."
        )

    device = torch.device("cuda")
    print(f"Dispositivo em uso: {device}")

    # Dados artificiais: y = 2x + 1
    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]], device=device)
    y = torch.tensor([[3.0], [5.0], [7.0], [9.0]], device=device)

    modelo = RegressaoLinearSimples().to(device)
    criterio = nn.MSELoss()
    otimizador = SGD(modelo.parameters(), lr=0.01)

    for epoca in range(1000):
        y_previsto = modelo(x)
        perda = criterio(y_previsto, y)

        otimizador.zero_grad()
        perda.backward()
        otimizador.step()

        if epoca % 200 == 0:
            print(f"Epoca {epoca:4d} | perda: {perda.item():.6f}")

    with torch.no_grad():
        teste = torch.tensor([[5.0]], device=device)
        previsao = modelo(teste)
        print(f"\nPara x=5, previsao do modelo: {previsao.item():.4f}")
