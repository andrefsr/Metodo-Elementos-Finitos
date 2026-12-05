// ============================================================================
// cilindro_enterrado.geo  -  GPR 2D: ar + solo homogeneo + cilindro enterrado
// Dominio total [-Lt,Lt]^2 (regiao fisica + PML). Unidades: metros.
//
// Gerar a malha (formato lido pelo seu MeshReader2D):
//     gmsh cilindro_enterrado.geo -2 -format msh2 -o cilindro_enterrado.msh
//
// Physical groups:  superficies 1 = Ar, 2 = Solo, 3 = Cilindro
//                   curvas     10 = Contorno_Externo
// ============================================================================

SetFactory("Built-in");

// ---------------------------- parametros -----------------------------------
Lt     = 1.0;          // semi-lado do dominio total
yi     = -0.15;        // interface ar/solo (acima = ar)
xc     = 0.0;          // centro do cilindro
yc     = -0.30;
R      = 0.07;         // raio do cilindro
eps_r  = 6.0;          // so para dimensionar a malha
h_ar   = 0.15;         // tamanho de elemento no ar
h_solo = h_ar / Sqrt(eps_r);
h_cil  = 0.022;        // tamanho de elemento junto ao cilindro

// ------------------------- retangulo externo -------------------------------
Point(1) = {-Lt, -Lt, 0, h_solo};
Point(2) = { Lt, -Lt, 0, h_solo};
Point(3) = { Lt,  yi, 0, h_solo};
Point(4) = { Lt,  Lt, 0, h_ar};
Point(5) = {-Lt,  Lt, 0, h_ar};
Point(6) = {-Lt,  yi, 0, h_solo};

Line(1) = {1, 2};      // base
Line(2) = {2, 3};      // lado direito (solo)
Line(3) = {3, 4};      // lado direito (ar)
Line(4) = {4, 5};      // topo
Line(5) = {5, 6};      // lado esquerdo (ar)
Line(6) = {6, 1};      // lado esquerdo (solo)
Line(7) = {3, 6};      // interface ar/solo

// ------------------------------ cilindro -----------------------------------
Point(10) = {xc,     yc,     0, h_cil};   // centro (so usado pelos arcos)
Point(11) = {xc + R, yc,     0, h_cil};
Point(12) = {xc,     yc + R, 0, h_cil};
Point(13) = {xc - R, yc,     0, h_cil};
Point(14) = {xc,     yc - R, 0, h_cil};

Circle(8)  = {11, 10, 12};
Circle(9)  = {12, 10, 13};
Circle(10) = {13, 10, 14};
Circle(11) = {14, 10, 11};

// ------------------------------ superficies --------------------------------
Curve Loop(1) = {1, 2, 7, 6};     // solo (contorno externo)
Curve Loop(2) = {3, 4, 5, -7};    // ar
Curve Loop(3) = {8, 9, 10, 11};   // cilindro

Plane Surface(1) = {1, 3};        // solo, com o cilindro como furo
Plane Surface(2) = {2};           // ar
Plane Surface(3) = {3};           // cilindro (compartilha o contorno com o solo -> malha conforme)

// --------------------------- physical groups -------------------------------
Physical Surface("Ar", 1)       = {2};
Physical Surface("Solo", 2)     = {1};
Physical Surface("Cilindro", 3) = {3};
Physical Curve("Contorno_Externo", 10) = {1, 2, 3, 4, 5, 6};

// Variante "cilindro PEC" (furo): apague a linha 'Physical Surface("Cilindro", 3)' acima
// e descomente a linha abaixo. O seu solver atual ja trata esse contorno como PEC.
// Physical Curve("Contorno_Cilindro", 11) = {8, 9, 10, 11};

// ------------------------------ opcoes de malha ----------------------------
Mesh.Algorithm      = 6;      // Frontal-Delaunay (boa qualidade de triangulos)
Mesh.MshFileVersion = 2.2;    // formato que o seu MeshReader2D le
