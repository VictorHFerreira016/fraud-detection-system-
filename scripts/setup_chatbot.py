"""
Script para configurar o chatbot e indexar os dados no Pinecone
"""
import sys
from pathlib import Path
import time

sys.path.append(str(Path(__file__).parent.parent))
from chatbot.vector_store import VectorStoreManager
from chatbot.config import Config

def setup_chatbot():
    print("=" * 60)
    print("🔄 CONFIGURAÇÃO DO CHATBOT - GROQ + PINECONE")
    print("=" * 60)
    
    # Validar configurações
    try:
        Config.validate_config()
        print("✅ Configurações válidas")
    except ValueError as e:
        print(f"❌ Erro de configuração: {e}")
        print("\nPor favor, configure seu arquivo .env com:")
        print("GROQ_API_KEY=sua_chave_groq")
        print("PINECONE_API_KEY=sua_chave_pinecone")
        return
    
    # Initialize vector store
    print("\n📊 CARREGANDO E INDEXANDO DADOS...")
    print("-" * 40)
    
    try:
        vector_manager = VectorStoreManager()
        
        print("🔍 Conectando ao Pinecone...")
        start_time = time.time()
        
        vector_store = vector_manager.initialize_vector_store()
        
        elapsed_time = time.time() - start_time
        print(f"✅ Vetorstore criado em {elapsed_time:.2f} segundos!")
        
        # Test retrieval
        print("\n🧪 TESTANDO RECUPERAÇÃO...")
        test_queries = [
            "fraudes",
            "motoristas",
            "veículos caminhão",
            "paradas não previstas"
        ]
        
        for query in test_queries:
            print(f"\nConsulta: '{query}'")
            results = vector_manager.query_vector_store(query, top_k=2)
            print(f"  → {len(results)} documentos encontrados")
            if results:
                print(f"  → Primeiro: {results[0].metadata.get('type', 'sem tipo')}")
        
        print("\n" + "=" * 60)
        print("✅ CHATBOT CONFIGURADO COM SUCESSO!")
        print("=" * 60)
        print("\n📋 PRÓXIMOS PASSOS:")
        print("1. Execute o Streamlit: streamlit run home.py")
        print("2. Acesse a página 'ChatBot' no menu lateral")
        print("3. Faça perguntas sobre seus dados!")
        print("\n💡 DICA: Use as perguntas de exemplo na sidebar")
        
    except Exception as e:
        print(f"❌ Erro durante a configuração: {str(e)}")
        print("\n🔧 SOLUÇÕES POSSÍVEIS:")
        print("1. Verifique suas chaves API no .env")
        print("2. Certifique-se que o Pinecone está acessível")
        print("3. Confirme que os arquivos de dados existem")
        raise

if __name__ == "__main__":
    setup_chatbot()