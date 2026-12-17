"""
Interface web (Streamlit) do atendimento virtual da Clínica Sorriso Vivo.

Toda a lógica de segurança fica em "atendimento_clinica.py" (guardrails,
instrução de sistema, temperatura e modelo). Este arquivo cuida só da tela.

Como rodar:  streamlit run app.py

Configurações (variável de ambiente ou .streamlit/secrets.toml):
    GEMINI_API_KEY    obrigatória
    SENHA_RECEPCAO    opcional: libera a edição do manual na Área da Recepção
    GEMINI_MODEL      opcional: troca o modelo sem mexer no código
"""

import hmac
import os
import re

import streamlit as st

st.set_page_config(page_title="Clínica Sorriso Vivo", page_icon="🦷", layout="centered")

try:
    import atendimento_clinica as clinica
except SystemExit:  # o módulo encerra o programa se o google-genai não carregar
    st.error("Não foi possível carregar a biblioteca google-genai. "
             "Veja a mensagem técnica no terminal ou nos logs do aplicativo.")
    st.stop()

SUGESTOES = [
    "Quanto custa a limpeza?",
    "Quais convênios vocês aceitam?",
    "Vocês abrem aos sábados?",
    "Quais são as formas de pagamento?",
]

ss = st.session_state


# ---------------------------------------------------------------------------
# FUNÇÕES DE APOIO
# ---------------------------------------------------------------------------

def ler_config(nome):
    """Procura primeiro nas variáveis de ambiente e depois no st.secrets."""
    valor = os.environ.get(nome, "").strip()
    if valor:
        return valor
    try:
        return str(st.secrets.get(nome, "")).strip()
    except FileNotFoundError:  # não existe secrets.toml neste computador
        return ""


def texto_seguro(texto):
    """Mostra o texto literalmente: sem isso, dois "R$" viram fórmula matemática."""
    texto = re.sub(r"([\\`*_{}\[\]()#+\-.!|~$<>])", r"\\\1", texto)
    return texto.replace("\n", "  \n")


def buscar_no_manual(manual, inicio):
    """Devolve o conteúdo da linha do manual que começa com o termo indicado."""
    for linha in manual.splitlines():
        linha = linha.strip().lstrip("- ").strip()
        if clinica.normalizar(linha).startswith(inicio):
            return linha.partition(":")[2].strip() or linha
    return "Não informado no manual"


def buscar_telefone(manual):
    achado = re.search(r"\(\d{2}\)\s*\d{4,5}-?\d{4}", manual)
    return achado.group() if achado else "Não informado no manual"


def obter_atendente(chave):
    """Cria o chat do Gemini uma vez por sessão e o reaproveita depois."""
    if ss.atendente is None:
        # O cliente fica guardado porque a conexão fecha se ele for descartado.
        ss.cliente = clinica.genai.Client(
            api_key=chave,
            http_options=clinica.types.HttpOptions(timeout=clinica.TEMPO_LIMITE_MS),
        )
        modelo = ler_config("GEMINI_MODEL") or clinica.MODELO_PADRAO
        ss.atendente = clinica.Atendente(ss.manual, ss.cliente, modelo)
    return ss.atendente


# ---------------------------------------------------------------------------
# AÇÕES DOS BOTÕES
# ---------------------------------------------------------------------------

def limpar_conversa():
    ss.mensagens = []
    ss.atendente = None  # o próximo envio começa um chat sem histórico
    ss.sugestao = None


def escolher_sugestao(texto):
    ss.sugestao = texto


def entrar_recepcao():
    correta = ler_config("SENHA_RECEPCAO")
    ss.recepcao_liberada = bool(correta) and hmac.compare_digest(
        ss.senha.encode(), correta.encode())
    ss.senha_errada = not ss.recepcao_liberada
    ss.senha = ""


def sair_recepcao():
    ss.recepcao_liberada = False


def aplicar_manual():
    novo = ss.editor.strip()
    if not novo:
        st.toast("O manual não pode ficar vazio.", icon=":material/warning:")
        return
    ss.manual = novo
    limpar_conversa()  # evita misturar respostas do manual antigo com o novo
    st.toast("Manual atualizado. A conversa foi reiniciada.", icon=":material/check_circle:")


def restaurar_manual():
    ss.manual = ss.editor = ss.manual_original
    limpar_conversa()
    st.toast("Manual original restaurado.", icon=":material/undo:")


# ---------------------------------------------------------------------------
# ESTADO DA SESSÃO (cada visitante tem o seu)
# ---------------------------------------------------------------------------

if "manual" not in ss:
    try:
        ss.manual_original = clinica.ler_manual(clinica.ARQUIVO_REGRAS)
    except (OSError, ValueError) as erro:
        st.error(f"Não consegui ler o arquivo {clinica.ARQUIVO_REGRAS.name}: {erro}")
        st.stop()
    ss.manual = ss.manual_original
    ss.mensagens = []
    ss.atendente = None
    ss.cliente = None
    ss.sugestao = None
    ss.recepcao_liberada = False
    ss.senha_errada = False


# ---------------------------------------------------------------------------
# BARRA LATERAL
# ---------------------------------------------------------------------------

with st.sidebar:
    st.subheader("🦷 Sorriso Vivo")
    st.markdown("**📍 Endereço**  \n" + texto_seguro(buscar_no_manual(ss.manual, "endereco")))
    st.markdown("**🕗 Horário**  \n" + texto_seguro(buscar_no_manual(ss.manual, "horario")))
    st.markdown("**📞 Telefone e WhatsApp**  \n" + texto_seguro(buscar_telefone(ss.manual)))

    st.button("Limpar Conversa", icon=":material/delete:", on_click=limpar_conversa,
              width="stretch")
    st.divider()

    with st.expander("Área da Recepção"):
        if ss.recepcao_liberada:
            if "editor" not in ss:
                ss.editor = ss.manual
            st.caption("As alterações valem só para esta sessão. Para torná-las "
                       "definitivas, baixe o arquivo e substitua o regras_clinica.txt.")
            with st.form("form_manual", border=False):
                st.text_area("Manual de atendimento", key="editor", height=380)
                st.form_submit_button("Aplicar alterações", type="primary",
                                      on_click=aplicar_manual, width="stretch")
            st.download_button("Baixar manual aplicado", ss.manual.encode("utf-8"),
                               file_name="regras_clinica.txt", mime="text/plain",
                               width="stretch")
            st.button("Restaurar original", on_click=restaurar_manual,
                      width="stretch")
            st.button("Sair da área", on_click=sair_recepcao, width="stretch")
        else:
            st.caption("Manual em uso (somente leitura)")
            with st.container(height=220):
                st.text(ss.manual)
            if ler_config("SENHA_RECEPCAO"):
                with st.form("form_senha", border=False):
                    st.text_input("Senha para editar", type="password", key="senha")
                    st.form_submit_button("Liberar edição", on_click=entrar_recepcao,
                                          width="stretch")
                if ss.senha_errada:
                    st.error("Senha incorreta.")
            else:
                st.info("Para liberar a edição, configure SENHA_RECEPCAO.")


# ---------------------------------------------------------------------------
# CONVERSA
# ---------------------------------------------------------------------------

AVATARES = {"user": "🙂", "assistant": "🦷"}


def mostrar(papel, texto):
    with st.chat_message(papel, avatar=AVATARES[papel]):
        st.markdown(texto_seguro(texto))


st.title("Clínica Sorriso Vivo")
st.caption("Assistente virtual com IA. Pode cometer erros; confirme informações "
           "importantes com a recepção e não envie documentos nem dados de saúde.")

chave_api = ler_config("GEMINI_API_KEY")
if not chave_api:
    st.error("Falta configurar a chave GEMINI_API_KEY para iniciar o atendimento.")
    st.markdown("- **No computador:** crie o arquivo `.streamlit/secrets.toml` com a linha "
                "`GEMINI_API_KEY = \"sua_chave\"`\n"
                "- **No Streamlit Cloud:** cole a mesma linha em *Settings > Secrets*")
    st.stop()

digitada = st.chat_input("Digite a sua dúvida...", max_chars=clinica.TAMANHO_MAXIMO)
pergunta = digitada or ss.sugestao
ss.sugestao = None

if not ss.mensagens and not pergunta:
    mostrar("assistant", "Olá! Seja bem-vindo(a) à Clínica Sorriso Vivo. Como posso ajudar?")
    colunas = st.columns(2)
    for n, texto in enumerate(SUGESTOES):
        colunas[n % 2].button(texto, key=f"sugestao_{n}", on_click=escolher_sugestao,
                              args=(texto,), width="stretch")

for mensagem in ss.mensagens:
    mostrar(mensagem["papel"], mensagem["texto"])

if pergunta:
    mostrar("user", pergunta)
    ss.mensagens.append({"papel": "user", "texto": pergunta})
    with st.chat_message("assistant", avatar=AVATARES["assistant"]):
        with st.spinner("Digitando..."):
            # responder() aplica os guardrails antes de qualquer chamada à IA.
            resposta = obter_atendente(chave_api).responder(pergunta)
        st.markdown(texto_seguro(resposta))
    ss.mensagens.append({"papel": "assistant", "texto": resposta})
