from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_core.documents import Document
from chatbot.config import Config
from chatbot.embeddings import EmbeddingManager
import pandas as pd
from typing import List
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))
from utils.data_loader import load_all_data, load_motoristas, load_veiculos, get_fraud_statistics, get_operational_metrics

class VectorStoreManager:
    def __init__(self):
        self.config = Config()
        self.config.validate_config()
        
        # Usar embeddings locais
        self.embedding_manager = EmbeddingManager()
        
        # Initialize Pinecone
        self.pc = Pinecone(api_key=self.config.PINECONE_API_KEY) # Exemplo de criação de índice 
        if "fraud" not in self.pc.list_indexes().names(): 
            self.pc.create_index( 
                name="fraud", 
                dimension=1536, 
                metric="euclidean", 
                spec=ServerlessSpec( 
                    cloud="aws", 
                    region="us-east-1" 
                ) 
            )
        
    def create_documents_from_data(self) -> List[Document]:
        """Create documents from all data sources"""
        documents = []
        
        # Load data
        df = load_all_data()
        df_motoristas = load_motoristas()
        df_veiculos = load_veiculos()
        fraud_stats = get_fraud_statistics(df)
        op_metrics = get_operational_metrics(df)
        
        print(f"📊 Criando documentos de {len(df)} viagens, {len(df_motoristas)} motoristas, {len(df_veiculos)} veículos")
        
        # 1. Documento com estatísticas gerais
        documents.append(Document(
            page_content=f"""
            ESTATÍSTICAS GERAIS DO SISTEMA DE LOGÍSTICA:
            
            TOTAL DE VIAGENS: {fraud_stats['total_viagens']:,}
            FRAUDES DETECTADAS: {fraud_stats['total_fraudes']:,}
            TAXA DE FRAUDE: {fraud_stats['taxa_fraude']:.2f}%
            VALOR TOTAL PERDIDO: R$ {fraud_stats['valor_perdido']:,.2f}
            DISTÂNCIA TOTAL PERCORRIDA: {op_metrics['distancia_total']:,.0f} km
            MOTORISTAS ATIVOS: {op_metrics['total_motoristas']}
            
            PERÍODO DOS DADOS: {df['data_saida'].min().strftime('%Y-%m-%d')} a {df['data_saida'].max().strftime('%Y-%m-%d')}
            """,
            metadata={"source": "estatisticas", "type": "geral", "category": "summary"}
        ))
        
        # 2. Análise por tipo de veículo
        fraudes_veiculo = df.groupby('tipo_veiculo').agg({
            'fraude': ['sum', 'count']
        }).reset_index()
        fraudes_veiculo.columns = ['tipo_veiculo', 'fraudes', 'total_viagens']
        
        for _, row in fraudes_veiculo.iterrows():
            taxa = (row['fraudes'] / row['total_viagens'] * 100) if row['total_viagens'] > 0 else 0
            documents.append(Document(
                page_content=f"""
                ANÁLISE POR TIPO DE VEÍCULO:
                
                TIPO: {row['tipo_veiculo']}
                TOTAL DE VIAGENS: {row['total_viagens']}
                FRAUDES: {row['fraudes']}
                TAXA DE FRAUDE: {taxa:.2f}%
                RISCO: {'ALTO' if taxa > fraud_stats['taxa_fraude'] else 'MODERADO' if taxa > 0 else 'BAIXO'}
                """,
                metadata={"source": "veiculos", "type": "tipo_veiculo", "tipo": row['tipo_veiculo'], "category": "analysis"}
            ))
        
        # 3. Perfil dos motoristas
        for _, motorista in df_motoristas.iterrows():
            # Calcular estatísticas específicas deste motorista
            motorista_viagens = df[df['id_motorista'] == motorista['id_motorista']]
            total_viagens_motorista = len(motorista_viagens)
            fraudes_motorista = motorista_viagens['fraude'].sum()
            taxa_fraude_motorista = (fraudes_motorista / total_viagens_motorista * 100) if total_viagens_motorista > 0 else 0
            
            documents.append(Document(
                page_content=f"""
                PERFIL DO MOTORISTA:
                
                NOME: {motorista['nome']}
                ID: {motorista['id_motorista']}
                AVALIAÇÃO MÉDIA: {motorista['avaliacao_media']:.2f}/5.0
                HISTÓRICO DE FRAUDES: {motorista['historico_fraudes']}
                TEMPO NA EMPRESA: {motorista['tempo_empresa_anos']} anos
                TOTAL DE VIAGENS: {total_viagens_motorista}
                FRAUDES RECENTES: {fraudes_motorista}
                TAXA DE FRAUDE: {taxa_fraude_motorista:.2f}%
                STATUS: {'RISCO ALTO' if taxa_fraude_motorista > 10 else 'RISCO MODERADO' if taxa_fraude_motorista > 5 else 'CONFIÁVEL'}
                """,
                metadata={
                    "source": "motoristas", 
                    "type": "motorista", 
                    "id": motorista['id_motorista'],
                    "category": "profile",
                    "risco": "alto" if taxa_fraude_motorista > 10 else "moderado" if taxa_fraude_motorista > 5 else "baixo"
                }
            ))
        
        # 4. Análise temporal
        df['mes'] = df['data_saida'].dt.to_period('M').astype(str)
        fraudes_mes = df.groupby('mes').agg({
            'fraude': ['sum', 'count']
        }).reset_index()
        fraudes_mes.columns = ['mes', 'fraudes', 'total']
        fraudes_mes['taxa'] = (fraudes_mes['fraudes'] / fraudes_mes['total'] * 100).round(2)
        
        for _, row in fraudes_mes.tail(6).iterrows():  # Últimos 6 meses
            documents.append(Document(
                page_content=f"""
                ANÁLISE TEMPORAL - MÊS: {row['mes']}
                
                TOTAL DE VIAGENS: {row['total']}
                FRAUDES: {row['fraudes']}
                TAXA DE FRAUDE: {row['taxa']}%
                TENDÊNCIA: {'ALTA' if row['taxa'] > fraudes_mes['taxa'].mean() else 'ESTÁVEL' if row['taxa'] > 0 else 'BAIXA'}
                """,
                metadata={"source": "temporal", "type": "mes", "mes": row['mes'], "category": "temporal"}
            ))
        
        # 5. Indicadores de fraude
        indicadores = {
            "Paradas não previstas": {
                "media_fraude": df[df['fraude'] == 1]['paradas_nao_previstas'].mean(),
                "media_normal": df[df['fraude'] == 0]['paradas_nao_previstas'].mean()
            },
            "Alteração de rota": {
                "taxa_fraude": (df[df['fraude'] == 1]['rota_alterada'].mean() * 100),
                "taxa_normal": (df[df['fraude'] == 0]['rota_alterada'].mean() * 100)
            },
            "Perda de peso": {
                "media_fraude": ((df[df['fraude'] == 1]['peso_saida_kg'] - df[df['fraude'] == 1]['peso_chegada_kg']).mean()),
                "media_normal": ((df[df['fraude'] == 0]['peso_saida_kg'] - df[df['fraude'] == 0]['peso_chegada_kg']).mean())
            }
        }
        
        documents.append(Document(
            page_content=f"""
            INDICADORES DE FRAUDE PRINCIPAIS:
            
            1. PARADAS NÃO PREVISTAS:
               - Viagens fraudulentas: {indicadores['Paradas não previstas']['media_fraude']:.1f} paradas em média
               - Viagens normais: {indicadores['Paradas não previstas']['media_normal']:.1f} paradas em média
            
            2. ALTERAÇÃO DE ROTA:
               - Viagens fraudulentas: {indicadores['Alteração de rota']['taxa_fraude']:.1f}% têm alteração
               - Viagens normais: {indicadores['Alteração de rota']['taxa_normal']:.1f}% têm alteração
            
            3. PERDA DE PESO:
               - Viagens fraudulentas: {indicadores['Perda de peso']['media_fraude']:.1f} kg perdidos em média
               - Viagens normais: {indicadores['Perda de peso']['media_normal']:.1f} kg perdidos em média
            
            CONCLUSÃO: Paradas não previstas e alterações de rota são fortes indicadores de fraude.
            """,
            metadata={"source": "indicadores", "type": "analise", "category": "insights"}
        ))
        
        # 6. Veículos com mais fraudes
        # 6. Veículos com mais fraudes
        # Alterado de 'placa' para 'id_veiculo', que é a coluna existente nos seus dados
        top_veiculos = df.groupby('id_veiculo').agg({
            'fraude': ['sum', 'count'],
            'tipo_veiculo': 'first'
        }).reset_index()
        top_veiculos.columns = ['id_veiculo', 'fraudes', 'total', 'tipo']
        top_veiculos = top_veiculos[top_veiculos['fraudes'] > 0].sort_values('fraudes', ascending=False).head(10)
        
        for _, row in top_veiculos.iterrows():
            taxa = (row['fraudes'] / row['total'] * 100) if row['total'] > 0 else 0
            documents.append(Document(
                page_content=f"""
                VEÍCULO COM HISTÓRICO DE FRAUDE:
                
                ID VEÍCULO: {row['id_veiculo']}
                TIPO: {row['tipo']}
                TOTAL DE VIAGENS: {row['total']}
                FRAUDES: {row['fraudes']}
                TAXA DE FRAUDE: {taxa:.2f}%
                RECOMENDAÇÃO: {'INVESTIGAÇÃO URGENTE' if taxa > 50 else 'MONITORAMENTO' if taxa > 20 else 'ATENÇÃO'}
                """,
                metadata={"source": "veiculos", "type": "veiculo_risco", "id_veiculo": str(row['id_veiculo']), "category": "risco"}
            ))
        
        print(f"✅ Criados {len(documents)} documentos para indexação")
        return documents
    
    def initialize_vector_store(self):
        """Initialize or get existing vector store"""
        index_name = self.config.PINECONE_INDEX_NAME
        
        # 1. Obter a dimensão real do seu modelo de embeddings
        correct_dimension = self.embedding_manager.get_dimension()
        
        existing_indexes = self.pc.list_indexes().names()

        # 2. Se o índice existe mas com a dimensão errada, precisamos deletar
        if index_name in existing_indexes:
            desc = self.pc.describe_index(index_name)
            if desc.dimension != correct_dimension:
                print(f"⚠️ Dimensão incorreta ({desc.dimension}). Deletando índice para recriar com {correct_dimension}...")
                self.pc.delete_index(index_name)
                existing_indexes = self.pc.list_indexes().names() # Atualiza lista

        # 3. Criar o índice se não existir
        if index_name not in existing_indexes:
            print(f"📝 Criando novo índice Pinecone: {index_name}...")
            self.pc.create_index(
                name=index_name,
                dimension=correct_dimension,
                metric='cosine',
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
            # Aguarda o índice ficar pronto
            while not self.pc.describe_index(index_name).status['ready']:
                time.sleep(1)
        else:
            print(f"✅ Índice '{index_name}' já existe e está correto.")

        
        # Criar documentos
        documents = self.create_documents_from_data()
        
        if not documents:
            raise ValueError("Nenhum documento criado para indexação")
        
        # Separar textos e metadados
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        
        # Gerar embeddings
        print("🔍 Gerando embeddings...")
        embeddings = self.embedding_manager.embed_documents(texts)
        
        # Conectar ao índice
        index = self.pc.Index(index_name)
        
        # Preparar vetores para upsert
        vectors = []
        for i, (text, embedding, metadata) in enumerate(zip(texts, embeddings, metadatas)):
            vectors.append({
                "id": f"doc_{i}",
                "values": embedding,
                "metadata": {**metadata, "text": text[:500]}  # Salvar texto parcial
            })
        
        # Fazer upsert em lotes
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            index.upsert(vectors=batch)
            print(f"📤 Enviado lote {i//batch_size + 1}/{(len(vectors)+batch_size-1)//batch_size}")
        
        print(f"✅ Indexados {len(vectors)} documentos no Pinecone")
        
        return index
    
    def get_vector_store(self):
        """Get existing vector store"""
        index_name = self.config.PINECONE_INDEX_NAME
        
        # Pega a lista de nomes de índices ativos
        active_indexes = self.pc.list_indexes().names()
        
        if index_name not in active_indexes:
            raise ValueError(f"Índice {index_name} não encontrado. Execute setup_chatbot.py primeiro.")
        
        return self.pc.Index(index_name)
    
    def query_vector_store(self, query: str, top_k: int = None):
        """Query the vector store"""
        top_k = top_k or self.config.TOP_K
        
        # Gerar embedding da query
        query_embedding = self.embedding_manager.embed_query(query)
        
        # Consultar Pinecone
        index = self.get_vector_store()
        results = index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            include_values=False
        )
        
        # Processar resultados
        documents = []
        for match in results.matches:
            doc = Document(
                page_content=match.metadata.get("text", ""),
                metadata=match.metadata
            )
            documents.append(doc)
        
        return documents