import pandas as pd
import numpy as np
import uuid
from datetime import datetime, timedelta

def expand_dataset(n_rows=10000):
    print(f"🚀 Iniciando geração de {n_rows} novas viagens realistas...")
    
    # 1. Carregar dados existentes para referência
    try:
        df_motoristas = pd.read_csv('motoristas.csv')
        df_veiculos = pd.read_csv('veiculos.csv')
        df_viagens_old = pd.read_csv('viagens.csv')
        df_operacoes_old = pd.read_csv('operacoes_viagem.csv')
    except Exception as e:
        print(f"❌ Erro ao carregar arquivos: {e}")
        return

    # 2. Gerar dados de Viagem
    novas_viagens = []
    novas_operacoes = []
    
    cidades = ['São Paulo', 'Rio de Janeiro', 'Santos', 'Curitiba', 'Belo Horizonte', 'Cuiabá', 'Manaus', 'Recife']
    
    for i in range(n_rows):
        # IDs e Referências
        id_v = str(uuid.uuid4())[:8]
        mot = df_motoristas.sample(1).iloc[0]
        vei = df_veiculos.sample(1).iloc[0]
        
        # Geometria da viagem
        dist = np.random.uniform(100, 2500)
        tempo_prev = dist / np.random.uniform(50, 70) # média 60km/h
        
        # Target: Fraude (5% de chance)
        is_fraud = 1 if np.random.random() < 0.05 else 0
        
        # --- LÓGICA REALISTA (O PULO DO GATO) ---
        
        # Tempo Real: Varia conforme trânsito/problemas (Normal tem atraso também)
        atraso_base = np.random.uniform(1.05, 1.30) if is_fraud else np.random.uniform(1.0, 1.2)
        tempo_real = tempo_prev * atraso_base
        
        # Rota Alterada: 
        # Na fraude, 70% alteram. No normal, 8% alteram por desvios/obras (Overlap!)
        rota_alt = 1 if (is_fraud and np.random.random() < 0.7) or (not is_fraud and np.random.random() < 0.08) else 0
        
        # Paradas:
        paradas = np.random.randint(2, 6) if is_fraud else np.random.randint(0, 3)
        
        # Peso:
        # Normal: Perda de 0.1% a 1.5% (natural). Fraude: Perda de 2% a 25%.
        peso_saida = np.random.uniform(vei['capacidade_kg'] * 0.5, vei['capacidade_kg'])
        if is_fraud:
            perda_pct = np.random.uniform(0.02, 0.25) # Algumas fraudes perdem pouco!
        else:
            perda_pct = np.random.uniform(0.001, 0.015)
        peso_chegada = peso_saida * (1 - perda_pct)
        
        # Combustível:
        consumo_esperado = dist / vei['consumo_medio_km_l']
        # Fraude consome mais (desvios), mas motorista ineficiente normal também gasta.
        mult_comb = np.random.uniform(1.2, 1.8) if is_fraud else np.random.uniform(0.95, 1.15)
        comb_real = consumo_esperado * mult_comb
        
        # Datas
        data_s = datetime.now() - timedelta(days=np.random.randint(1, 365))
        data_c = data_s + timedelta(hours=tempo_real)

        # Append Viagens
        novas_viagens.append({
            'id_viagem': id_v, 'id_motorista': mot['id_motorista'], 'id_veiculo': vei['id_veiculo'],
            'origem': np.random.choice(cidades), 'destino': np.random.choice(cidades),
            'distancia_km': round(dist, 2), 'tempo_previsto_horas': round(tempo_prev, 2),
            'tempo_real_horas': round(tempo_real, 2), 'valor_frete': round(dist * 4.5, 2),
            'data_saida': data_s.strftime('%Y-%m-%d %H:%M:%S.%f'),
            'data_chegada': data_c.strftime('%Y-%m-%d %H:%M:%S.%f')
        })
        
        # Append Operações
        novas_operacoes.append({
            'id_viagem': id_v, 'peso_saida_kg': round(peso_saida, 2), 'peso_chegada_kg': round(peso_chegada, 2),
            'combustivel_previsto_l': round(consumo_esperado, 2), 'combustivel_real_l': round(comb_real, 2),
            'paradas_nao_previstas': paradas, 'rota_alterada': rota_alt, 'fraude': is_fraud
        })

    # 3. Concatenar e Salvar
    df_v_new = pd.concat([df_viagens_old, pd.DataFrame(novas_viagens)], ignore_index=True)
    df_o_new = pd.concat([df_operacoes_old, pd.DataFrame(novas_operacoes)], ignore_index=True)
    
    df_v_new.to_csv('viagens.csv', index=False)
    df_o_new.to_csv('operacoes_viagem.csv', index=False)
    
    # 4. Criar o Portfólio Master (Merge Completo)
    df_master = df_v_new.merge(df_o_new, on='id_viagem')
    df_master = df_master.merge(df_motoristas, on='id_motorista')
    df_master = df_master.merge(df_veiculos, on='id_veiculo')
    
    df_master.to_csv('dados_logistica_portifolio.csv', index=False)
    
    print(f"✅ Concluído! Dataset agora possui {len(df_master)} registros.")
    print(f"📊 Fraudes: {df_master['fraude'].sum()} ({df_master['fraude'].mean()*100:.2f}%)")

if __name__ == "__main__":
    expand_dataset(10000)