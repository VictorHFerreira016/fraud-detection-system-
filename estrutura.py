import os

IGNORAR_PASTAS = {
    "venv", ".venv", "__pycache__", ".git", "node_modules"
}

IGNORAR_EXTENSOES = {
    ".pyc", ".log", ".tmp"
}

def listar_estrutura(pasta, nivel=0):
    try:
        itens = sorted(os.listdir(pasta))
    except PermissionError:
        return

    for item in itens:
        # ignora arquivos/pastas ocultos
        if item.startswith("."):
            continue

        caminho = os.path.join(pasta, item)

        # ignora pastas específicas
        if os.path.isdir(caminho) and item in IGNORAR_PASTAS:
            continue

        # ignora extensões inúteis
        if os.path.isfile(caminho):
            _, ext = os.path.splitext(item)
            if ext in IGNORAR_EXTENSOES:
                continue

        print("  " * nivel + f"- {item}")

        if os.path.isdir(caminho):
            listar_estrutura(caminho, nivel + 1)

# 👇 coloque o caminho da pasta principal do projeto
listar_estrutura(r"C:\Users\Aluno\OneDrive\Desktop\PROJETOS PYTHON\FRAUD DETECTION PROJECT")
