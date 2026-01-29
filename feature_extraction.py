import os
import SimpleITK as sitk
import nibabel as nib
import torch
import numpy as np
from skimage import measure
import open3d as o3d
from skm_tea import get_model_from_zoo
from segmentation_models_pytorch import FPN
import matplotlib.pyplot as plt
from scipy.ndimage import rotate  

def convert_nrrd_to_nifti_sitk(nrrd_path, output_nii_path):
    image = sitk.ReadImage(nrrd_path)
    print(f"Dimensões do volume NRRD: {image.GetSize()}")
    sitk.WriteImage(image, output_nii_path)
    print(f"Arquivo NIfTI salvo em: {output_nii_path}")

def process_and_segment(volume, model, device, target_class=None, model_type="skmtea"):
    volume = np.transpose(volume, (1, 0, 2))
    print(f"Volume reordenado para dimensões: {volume.shape}")
    mean, std = np.mean(volume), np.std(volume)
    volume = (volume - mean) / std
    segmentations = []
    for i in range(volume.shape[2]):
        slice_image = volume[:, :, i]
        slice_tensor = torch.tensor(slice_image).unsqueeze(0).unsqueeze(0).float().to(device)
        with torch.no_grad():
            if model_type == "skmtea":
                logits = model({"image": slice_tensor})
                prediction = logits["sem_seg_logits"].sigmoid().cpu().numpy()
                class_segmentation = prediction[0, target_class, :, :]
            elif model_type == "own":
                logits = model(slice_tensor)
                prediction = torch.sigmoid(logits).cpu().numpy()
                class_segmentation = prediction[0, 0, :, :]
            else:
                raise ValueError("Tipo de modelo desconhecido. Use 'skmtea' ou 'own'.")
            segmentations.append(class_segmentation)
    segmentation_volume = np.stack(segmentations, axis=-1)
    return segmentation_volume

def correct_volume_rotation_z(volume_path, output_path):
    nifti_data = nib.load(volume_path)
    volume = nifti_data.get_fdata()
    affine = nifti_data.affine
    corrected_volume = np.rot90(volume, k=1, axes=(0, 1))
    corrected_nifti = nib.Nifti1Image(corrected_volume, affine)
    nib.save(corrected_nifti, output_path)
    print(f"Volume corrigido salvo em: {output_path}")

def save_nifti(volume, affine, output_path, threshold=0.2):
    segmentation_volume_int32 = (volume > threshold).astype(np.int32)
    segmentation_nifti = nib.Nifti1Image(segmentation_volume_int32, affine)
    nib.save(segmentation_nifti, output_path)

def get_mesh_from_nifti(nifti_path, threshold=0.5):
    nifti_data = nib.load(nifti_path)
    volume = nifti_data.get_fdata()
    if np.sum(volume) == 0:
        print(f"Erro: Segmentação vazia no arquivo {nifti_path}.")
        return None, None
    affine = nifti_data.affine
    verts, faces, _, _ = measure.marching_cubes(volume > threshold, step_size=1)
    verts_homogeneous = np.c_[verts, np.ones(len(verts))]
    verts_transformed = (affine @ verts_homogeneous.T).T[:, :3]
    return verts_transformed, faces

def process_mesh(mesh, pre_smooth_iterations=3, target_triangles=5000, post_smooth_iterations=3):
    mesh = mesh.filter_smooth_simple(number_of_iterations=pre_smooth_iterations)
    mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
    mesh = mesh.filter_smooth_simple(number_of_iterations=post_smooth_iterations)
    mesh.compute_vertex_normals()
    return mesh

def save_processed_mesh(verts, faces, output_path):
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(faces)
    if len(np.asarray(mesh.vertices)) == 0 or len(np.asarray(mesh.triangles)) == 0:
        print("Erro: Malha vazia.")
        return
    mesh = process_mesh(mesh)
    o3d.io.write_triangle_mesh(output_path, mesh, write_ascii=False)

def identify_knee_side_from_position(volume, affine):
    voxel_size = np.abs(np.diag(affine[:3, :3]))
    volume_center = np.array(volume.shape) / 2.0
    center_physical = np.dot(affine[:3, :3], volume_center) + affine[:3, 3]
    lateral_position = center_physical[0]
    print(f"Posição lateral (coordenada física): {lateral_position:.2f}")
    if lateral_position > 0:
        print("Joelho identificado como direito com base na posição.")
        return "direito"
    elif lateral_position < 0:
        print("Joelho identificado como esquerdo com base na posição.")
        return "esquerdo"
    else:
        print("Não foi possível determinar o lado com base na posição.")
        return None

def mirror_mesh(verts, faces):
    print("Espelhando a malha 3D ao longo do eixo sagital...")
    verts[:, 0] = -verts[:, 0]
    return verts, faces

# Loop para processar múltiplos arquivos
input_folder = "/content/drive/MyDrive/dados_projeto/Teste/dados_analise/casos"
output_base_folder = "/content/drive/MyDrive/dados_projeto/Teste/resultados"
os.makedirs(output_base_folder, exist_ok=True)

# Carregar modelos
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando o dispositivo: {DEVICE}")
model_skmtea = get_model_from_zoo(cfg_or_file="config.yaml", weights_path="model.ckpt").to(DEVICE).eval()
model_own = FPN(encoder_name="mobilenet_v2", encoder_weights=None, in_channels=1, classes=1).to(DEVICE)
checkpoint_path = "/content/drive/MyDrive/dados_projeto/checkpoints/best_model.pt"
model_own.load_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
model_own.eval()

for file_name in os.listdir(input_folder):
    if file_name.endswith(".nrrd"):
        nrrd_file_path = os.path.join(input_folder, file_name)
        patient_id = file_name.split("_")[1]
        output_folder = os.path.join(output_base_folder, f"paciente_{patient_id}")
        os.makedirs(output_folder, exist_ok=True)
        print(f"\nProcessando {file_name}...")

        # Conversão
        nii_output_path = os.path.join(output_folder, "volume.nii")
        convert_nrrd_to_nifti_sitk(nrrd_file_path, nii_output_path)

        # Processamento
        sagittal_nifti = nib.load(nii_output_path)
        sagittal_volume = sagittal_nifti.get_fdata()
        affine = sagittal_nifti.affine
        knee_side = identify_knee_side_from_position(sagittal_volume, affine)

        # Segmentação modelo próprio
        segmentation_volume_own = process_and_segment(sagittal_volume, model_own, DEVICE, model_type="own")
        nifti_output_path_own = os.path.join(output_folder, "segmentacao_own.nii")
        save_nifti(segmentation_volume_own, affine, nifti_output_path_own)
        corrected_output_path_own = os.path.join(output_folder, "segmentacao_own_corrigida.nii")
        correct_volume_rotation_z(nifti_output_path_own, corrected_output_path_own)

        verts, faces = get_mesh_from_nifti(corrected_output_path_own)
        if verts is not None and faces is not None:
            if knee_side == "esquerdo":
                verts, faces = mirror_mesh(verts, faces)
            stl_output_path_own = os.path.join(output_folder, "own_corrigida_suavizada.stl")
            save_processed_mesh(verts, faces, stl_output_path_own)

        # Segmentação SKM-TEA
        for target_class in [1, 2, 3]:
            print(f"Segmentando a classe {target_class} com SKM-TEA...")
            segmentation_volume_skmtea = process_and_segment(sagittal_volume, model_skmtea, DEVICE, target_class, model_type="skmtea")
            nifti_output_path_skmtea = os.path.join(output_folder, f"segmentacao_skmtea_classe_{target_class}.nii")
            save_nifti(segmentation_volume_skmtea, affine, nifti_output_path_skmtea)
            corrected_output_path_skmtea = os.path.join(output_folder, f"segmentacao_skmtea_classe_{target_class}_corrigida.nii")
            correct_volume_rotation_z(nifti_output_path_skmtea, corrected_output_path_skmtea)
            verts, faces = get_mesh_from_nifti(corrected_output_path_skmtea)
            if verts is not None and faces is not None:
                if knee_side == "esquerdo":
                    verts, faces = mirror_mesh(verts, faces)
                stl_output_path_skmtea = os.path.join(output_folder, f"skmtea_classe_{target_class}_corrigida_suavizada.stl")
                save_processed_mesh(verts, faces, stl_output_path_skmtea)
        print(f"Processamento concluído para {file_name}.")

print("\nProcesso completo para todos os pacientes!")

import pyvista as pv
import meshio
from google.colab import drive

# Montar o Google Drive
drive.mount('/content/drive')

# Função para salvar a malha em STL usando meshio
def salvar_stl(malha, caminho_stl):
    """Exporta uma malha PyVista para STL usando meshio."""
    points = malha.points
    if not malha.is_all_triangles:
        raise ValueError("A malha não é composta apenas por triângulos. Triangularize a malha antes de salvar.")
    cells = malha.faces.reshape(-1, 4)[:, 1:]  # Extrair células triangulares
    meshio.write_points_cells(caminho_stl, points, [("triangle", cells)])
    print(f"Malha salva em: {caminho_stl}")

# Especificar o caminho da malha no Google Drive
caminho_entrada = '/content/drive/MyDrive/dados_projeto/Teste/resultados_casos/paciente_001/skmtea_classe_1_corrigida_suavizada.stl'
caminho_saida = '/content/drive/MyDrive/dados_projeto/Teste/resultados_casos/paciente_001/malha_filtrada.stl'

# Carregar a malha
print(f"Carregando a malha: {caminho_entrada}")
malha = pv.read(caminho_entrada)

# Diagnóstico inicial
print("Diagnóstico da malha:")
print(f"  Número de células (faces): {malha.n_cells}")
print(f"  Número de pontos (vértices): {malha.n_points}")

# Diagnosticar os tipos de células presentes
print("Diagnóstico das células presentes na malha:")
if malha.is_all_triangles:
    print("A malha já é composta apenas por triângulos.")
else:
    print("A malha contém células que não são triângulos.")

# Triangular a malha para compatibilidade com STL
print("\nTriangulando a malha para compatibilidade com STL...")
malha = malha.triangulate()

# Separar componentes conectados usando o connectivity filter
print("\nSeparando componentes conectados...")
conectados = malha.connectivity()

# Extrair componentes únicos
rotulados = conectados["RegionId"]
n_componentes = len(set(rotulados))
print(f"Componentes encontrados: {n_componentes}")

# Identificar o maior componente baseado na área
maior_componente_id = max(set(rotulados), key=lambda r: conectados.threshold([r, r], scalars="RegionId").area)
maior_componente = conectados.threshold([maior_componente_id, maior_componente_id], scalars="RegionId")
maior_componente = maior_componente.extract_surface()  # Converte para PolyData
maior_componente_area = maior_componente.area
print(f"Maior componente encontrado com área: {maior_componente_area:.2f}")

# Selecionar componentes maiores ou iguais a 50% da área do maior componente
limiar_area = 0.5 * maior_componente_area
componentes_selecionados = []

for i in set(rotulados):
    componente = conectados.threshold([i, i], scalars="RegionId").extract_surface()
    if componente.area >= limiar_area and i != maior_componente_id:
        componentes_selecionados.append(componente)
        print(f"Componente {i} adicionado com área: {componente.area:.2f}")

# Combinar o maior componente com os selecionados
print("\nCombinando componentes...")
todos_componentes = [maior_componente] + componentes_selecionados
malha_final = pv.MultiBlock(todos_componentes).combine().extract_surface()  # Extrair superfície final

# Salvar a malha resultante
print(f"\nSalvando a malha final em: {caminho_saida}")
salvar_stl(malha_final, caminho_saida)

print("\nProcessamento concluído. Verifique o arquivo exportado no Google Drive.")

# FILTRO DE MALHA STL FINAL COM LOOP PARA TODOS PACIENTES (EXCLUI COMPONENTES PEQUENOS)

import pyvista as pv
import meshio
from google.colab import drive
import os

# Montar o Google Drive
drive.mount('/content/drive')

# Função para salvar a malha em STL usando meshio
def salvar_stl(malha, caminho_stl):
    """Exporta uma malha PyVista para STL usando meshio."""
    points = malha.points
    if not malha.is_all_triangles:
        raise ValueError("A malha não é composta apenas por triângulos. Triangularize a malha antes de salvar.")
    cells = malha.faces.reshape(-1, 4)[:, 1:]  # Extrair células triangulares
    meshio.write_points_cells(caminho_stl, points, [("triangle", cells)])
    print(f"Malha salva em: {caminho_stl}")

# Caminho base da pasta de resultados
caminho_base = '/content/drive/MyDrive/dados_projeto/Teste/resultados_controles'

# Mapear os arquivos para os nomes finais
mapa_nomes = {
    "own_corrigida_suavizada.stl": "tibia_final.stl",
    "skmtea_classe_1_corrigida_suavizada.stl": "cartilagem_femoral_final.stl",
    "skmtea_classe_2_corrigida_suavizada.stl": "cartilagem_tibial_final.stl",
    "skmtea_classe_3_corrigida_suavizada.stl": "meniscos_final.stl",
}

# Lista de pacientes
pacientes = [f"paciente_{str(i).zfill(3)}" for i in range(1, 51)]

# Processar todas as malhas de todos os pacientes
for paciente in pacientes:
    pasta_paciente = os.path.join(caminho_base, paciente)
    print(f"\nProcessando malhas do {paciente}...")

    for entrada, saida in mapa_nomes.items():
        caminho_entrada = os.path.join(pasta_paciente, entrada)
        caminho_saida = os.path.join(pasta_paciente, saida)

        print(f"\nCarregando a malha: {caminho_entrada}")
        malha = pv.read(caminho_entrada)

        # Diagnóstico inicial
        print("Diagnóstico da malha:")
        print(f"  Número de células (faces): {malha.n_cells}")
        print(f"  Número de pontos (vértices): {malha.n_points}")

        # Triangularizar a malha para compatibilidade com STL
        print("\nTriangulando a malha para compatibilidade com STL...")
        malha = malha.triangulate()

        # Separar componentes conectados usando o connectivity filter
        print("\nSeparando componentes conectados...")
        conectados = malha.connectivity()

        # Extrair componentes únicos
        rotulados = conectados["RegionId"]
        n_componentes = len(set(rotulados))
        print(f"Componentes encontrados: {n_componentes}")

        # Identificar o maior componente baseado na área
        maior_componente_id = max(set(rotulados), key=lambda r: conectados.threshold([r, r], scalars="RegionId").area)
        maior_componente = conectados.threshold([maior_componente_id, maior_componente_id], scalars="RegionId")
        maior_componente = maior_componente.extract_surface()  # Converte para PolyData
        maior_componente_area = maior_componente.area
        print(f"Maior componente encontrado com área: {maior_componente_area:.2f}")

        # Selecionar componentes maiores ou iguais a 50% da área do maior componente
        limiar_area = 0.1 * maior_componente_area
        componentes_selecionados = []

        for i in set(rotulados):
            componente = conectados.threshold([i, i], scalars="RegionId").extract_surface()
            if componente.area >= limiar_area and i != maior_componente_id:
                componentes_selecionados.append(componente)
                print(f"Componente {i} adicionado com área: {componente.area:.2f}")

        # Combinar o maior componente com os selecionados
        print("\nCombinando componentes...")
        todos_componentes = [maior_componente] + componentes_selecionados
        malha_final = pv.MultiBlock(todos_componentes).combine().extract_surface()  # Extrair superfície final

        # Salvar a malha resultante
        print(f"\nSalvando a malha final em: {caminho_saida}")
        salvar_stl(malha_final, caminho_saida)

print("\nProcessamento concluído. Verifique os arquivos exportados no Google Drive.")

import pyvista as pv
import meshio
from google.colab import drive
import os

# Montar o Google Drive
drive.mount('/content/drive')

# Função para salvar a malha em STL usando meshio
def salvar_stl(malha, caminho_stl):
    """Exporta uma malha PyVista para STL usando meshio."""
    points = malha.points
    if not malha.is_all_triangles:
        raise ValueError("A malha não é composta apenas por triângulos. Triangularize a malha antes de salvar.")
    cells = malha.faces.reshape(-1, 4)[:, 1:]  # Extrair células triangulares
    meshio.write_points_cells(caminho_stl, points, [("triangle", cells)])
    print(f"Malha salva em: {caminho_stl}")

# Caminho base da pasta de resultados
caminho_base = '/content/drive/MyDrive/dados_projeto/Teste/resultados_controles'

# Mapear os arquivos para os nomes finais
mapa_nomes = {
    "own_corrigida_suavizada.stl": "tibia_final.stl",
    "skmtea_classe_1_corrigida_suavizada.stl": "cartilagem_femoral_final.stl",
    "skmtea_classe_2_corrigida_suavizada.stl": "cartilagem_tibial_final.stl",
    "skmtea_classe_3_corrigida_suavizada.stl": "meniscos_final.stl",
}

# Lista de pacientes
pacientes = [f"paciente_{str(i).zfill(3)}" for i in range(1, 51)]

# Processar todas as malhas de todos os pacientes
for paciente in pacientes:
    pasta_paciente = os.path.join(caminho_base, paciente)
    print(f"\nProcessando malhas do {paciente}...")

    for entrada, saida in mapa_nomes.items():
        caminho_entrada = os.path.join(pasta_paciente, entrada)
        caminho_saida = os.path.join(pasta_paciente, saida)

        print(f"\nCarregando a malha: {caminho_entrada}")
        malha = pv.read(caminho_entrada)

        # Diagnóstico inicial
        print("Diagnóstico da malha:")
        print(f"  Número de células (faces): {malha.n_cells}")
        print(f"  Número de pontos (vértices): {malha.n_points}")

        # Triangularizar a malha para compatibilidade com STL
        print("\nTriangulando a malha para compatibilidade com STL...")
        malha = malha.triangulate()

        # Separar componentes conectados usando o connectivity filter
        print("\nSeparando componentes conectados...")
        conectados = malha.connectivity()

        # Extrair componentes únicos
        rotulados = conectados["RegionId"]
        n_componentes = len(set(rotulados))
        print(f"Componentes encontrados: {n_componentes}")

        # Identificar o maior componente baseado na área
        maior_componente_id = max(set(rotulados), key=lambda r: conectados.threshold([r, r], scalars="RegionId").area)
        maior_componente = conectados.threshold([maior_componente_id, maior_componente_id], scalars="RegionId")
        maior_componente = maior_componente.extract_surface()  # Converte para PolyData
        maior_componente_area = maior_componente.area
        print(f"Maior componente encontrado com área: {maior_componente_area:.2f}")

        # Selecionar componentes maiores ou iguais a 50% da área do maior componente
        limiar_area = 0.1 * maior_componente_area
        componentes_selecionados = []

        for i in set(rotulados):
            componente = conectados.threshold([i, i], scalars="RegionId").extract_surface()
            if componente.area >= limiar_area and i != maior_componente_id:
                componentes_selecionados.append(componente)
                print(f"Componente {i} adicionado com área: {componente.area:.2f}")

        # Combinar o maior componente com os selecionados
        print("\nCombinando componentes...")
        todos_componentes = [maior_componente] + componentes_selecionados
        malha_final = pv.MultiBlock(todos_componentes).combine().extract_surface()  # Extrair superfície final

        # Salvar a malha resultante
        print(f"\nSalvando a malha final em: {caminho_saida}")
        salvar_stl(malha_final, caminho_saida)

print("\nProcessamento concluído. Verifique os arquivos exportados no Google Drive.")

import pyvista as pv
import meshio
from google.colab import drive
import os

# Montar o Google Drive
drive.mount('/content/drive')

# Função para salvar a malha em STL usando meshio
def salvar_stl(malha, caminho_stl):
    """Exporta uma malha PyVista para STL usando meshio."""
    points = malha.points
    if not malha.is_all_triangles:
        raise ValueError("A malha não é composta apenas por triângulos. Triangularize a malha antes de salvar.")
    cells = malha.faces.reshape(-1, 4)[:, 1:]  # Extrair células triangulares
    meshio.write_points_cells(caminho_stl, points, [("triangle", cells)])
    print(f"Malha salva em: {caminho_stl}")

# Função para agrupar componentes medial e lateral
def agrupar_medial_lateral(malha, centroide_x):
    """Agrupa todos os componentes em medial e lateral com base no centroide no eixo X."""
    conectados = malha.connectivity()
    medial_componentes = []
    lateral_componentes = []

    # Separar componentes conectados
    rotulados = conectados["RegionId"]
    for i in set(rotulados):
        componente = conectados.threshold([i, i], scalars="RegionId").extract_surface()
        min_x = componente.points[:, 0].min()  # Menor valor de X no componente
        max_x = componente.points[:, 0].max()  # Maior valor de X no componente
        if max_x <= centroide_x:  # Todos os pontos do componente estão à esquerda do centroide
            lateral_componentes.append(componente)
        elif min_x >= centroide_x:  # Todos os pontos do componente estão à direita do centroide
            medial_componentes.append(componente)

    # Combinar os componentes agrupados
    medial = pv.MultiBlock(medial_componentes).combine().extract_surface() if medial_componentes else None
    lateral = pv.MultiBlock(lateral_componentes).combine().extract_surface() if lateral_componentes else None
    return medial, lateral

# Caminho base da pasta de resultados
caminho_base = '/content/drive/MyDrive/dados_projeto/Teste/resultados_controles'

# Arquivos de interesse
arquivos_interesse = ["cartilagem_tibial_final.stl", "meniscos_final.stl"]

# Processar as malhas de menisco e cartilagem tibial
for paciente in [f"paciente_{str(i).zfill(3)}" for i in range(1, 51)]:
    pasta_paciente = os.path.join(caminho_base, paciente)
    print(f"\nProcessando malhas do {paciente}...")

    for arquivo in arquivos_interesse:
        caminho_entrada = os.path.join(pasta_paciente, arquivo)
        print(f"\nCarregando a malha: {caminho_entrada}")
        malha = pv.read(caminho_entrada)

        # Diagnóstico inicial
        print("Diagnóstico da malha:")
        print(f"  Número de células (faces): {malha.n_cells}")
        print(f"  Número de pontos (vértices): {malha.n_points}")

        # Triangularizar a malha para compatibilidade com STL
        print("\nTriangulando a malha para compatibilidade com STL...")
        malha = malha.triangulate()

        # Calcular o centroide da malha
        centroide_x = malha.center[0]
        print(f"Centroide no eixo X: {centroide_x:.2f}")

        # Separar em medial e lateral
        print("\nSeparando componentes medial e lateral...")
        medial, lateral = agrupar_medial_lateral(malha, centroide_x)

        # Salvar os resultados
        if medial:
            salvar_stl(medial, os.path.join(pasta_paciente, arquivo.replace(".stl", "_medial.stl")))
        if lateral:
            salvar_stl(lateral, os.path.join(pasta_paciente, arquivo.replace(".stl", "_lateral.stl")))

print("\nProcessamento concluído. Verifique os arquivos exportados no Google Drive.")

  !pip install plotly open3d -q

import open3d as o3d
import numpy as np
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from google.colab import drive

# Montar o Google Drive
drive.mount('/content/drive', force_remount=True)

# Caminhos para os arquivos .ply
tibia_ply_path = '/content/drive/MyDrive/dados_projeto/nuvens_casos/paciente_002/tibia_final/tibia_final.ply'
cartilagem_ply_path = '/content/drive/MyDrive/dados_projeto/nuvens_casos/paciente_002/cartilagem_tibial_final_lateral/cartilagem_tibial_final_lateral.ply'
cartilagem_medial_ply_path = '/content/drive/MyDrive/dados_projeto/nuvens_casos/paciente_002/cartilagem_tibial_final_medial/cartilagem_tibial_final_medial.ply'
menisco_lateral_ply_path = '/content/drive/MyDrive/dados_projeto/nuvens_casos/paciente_002/meniscos_final_lateral/meniscos_final_lateral.ply'
menisco_medial_ply_path = '/content/drive/MyDrive/dados_projeto/nuvens_casos/paciente_002/meniscos_final_medial/meniscos_final_medial.ply'

# Carregar nuvens de pontos
def load_cloud(file_path):
    cloud = o3d.io.read_point_cloud(file_path)
    points = np.asarray(cloud.points)
    if points.size == 0:
        raise ValueError(f"A nuvem de pontos no arquivo {file_path} está vazia.")
    return points

# Processar todas as estruturas
tibia_points = load_cloud(tibia_ply_path)
cartilagem_points = load_cloud(cartilagem_ply_path)
cartilagem_medial_points = load_cloud(cartilagem_medial_ply_path)
menisco_lateral_points = load_cloud(menisco_lateral_ply_path)
menisco_medial_points = load_cloud(menisco_medial_ply_path)

structures = {
    "Cartilagem Lateral": (cartilagem_points, cartilagem_ply_path),
    "Cartilagem Medial": (cartilagem_medial_points, cartilagem_medial_ply_path),
    "Menisco Lateral": (menisco_lateral_points, menisco_lateral_ply_path),
    "Menisco Medial": (menisco_medial_points, menisco_medial_ply_path)
}

all_lines = []
all_clouds = []
results = {}

# Adicionar a nuvem de pontos da tíbia
tibia_cloud_scatter = go.Scatter3d(
    x=tibia_points[:, 0],
    y=tibia_points[:, 1],
    z=tibia_points[:, 2],
    mode='markers',
    marker=dict(size=2, color='blue', opacity=0.5),
    name='Nuvem de Pontos Tíbia'
)
all_clouds.append(tibia_cloud_scatter)

for name, (points, path) in structures.items():
    # Adicionar a nuvem de pontos à visualização
    cloud_scatter = go.Scatter3d(
        x=points[:, 0],
        y=points[:, 1],
        z=points[:, 2],
        mode='markers',
        marker=dict(size=2, opacity=0.5),
        name=f"Nuvem de Pontos {name}"
    )
    all_clouds.append(cloud_scatter)

    # Processar linhas e ângulos
    lines, angles = process_structure(path, name, tibia_points)
    for line in lines:
        # Ajustar as linhas para começar do centro da estrutura
        center = np.mean(points, axis=0)
        line['x'] = [center[0], center[0] + (line['x'][1] - line['x'][0])]
        line['y'] = [center[1], center[1] + (line['y'][1] - line['y'][0])]
        line['z'] = [center[2], center[2] + (line['z'][1] - line['z'][0])]
    all_lines.extend(lines)
    results[name] = angles

# Comparações adicionais entre estruturas
comparisons = [
    ("Menisco Medial", "Menisco Lateral"),
    ("Menisco Medial", "Cartilagem Medial"),
    ("Cartilagem Medial", "Cartilagem Lateral"),
    ("Cartilagem Lateral", "Menisco Lateral")
]

print("\nComparação de Ângulos entre Estruturas:")
for struct1, struct2 in comparisons:
    print(f"\n{struct1} vs {struct2}:")
    for plane in ['XY', 'XZ', 'YZ']:
        angle_diff = abs(results[struct1][plane] - results[struct2][plane])
        print(f" - Diferença no Plano {plane}: {angle_diff:.2f}°")

# Visualizar resultados
print("\nComparação de Ângulos com o Eixo Longo da Tíbia:")
for name, angles in results.items():
    print(f"\n{name}:")
    for plane, angle in angles.items():
        print(f" - Ângulo no Plano {plane}: {angle:.2f}°")

# Visualização com Plotly
tibia_line = go.Scatter3d(
    x=tibia_line_points[:, 0],
    y=tibia_line_points[:, 1],
    z=tibia_line_points[:, 2],
    mode='lines',
    line=dict(color='red', width=5),
    name='Eixo Longo Tíbia'
)

layout = go.Layout(
    title="Linhas e Nuvens de Pontos das Estruturas nos Planos Anatômicos",
    scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='Z', aspectmode='data')
)

fig = go.Figure(data=[tibia_line] + all_clouds + all_lines, layout=layout)
fig.show()

