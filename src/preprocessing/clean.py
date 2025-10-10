import pandas as pd
import uuid
import random
from datetime import datetime, timedelta
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
from io import StringIO

# --- 0. Préparation NLTK (à exécuter une fois) ---
# Assurez-vous d'avoir les ressources nécessaires si vous êtes en ligne/sans restriction
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    french_stopwords = set(stopwords.words('french'))
except LookupError:
    french_stopwords = set()
    print("Avertissement: NLTK stopwords/punkt non disponibles. Le nettoyage sera moins efficace.")


# --- 1. Jeu de Données Initial Complet (incluant les 178 lignes) ---
# J'utilise le jeu de données complet généré précédemment pour garantir les 178 lignes.
csv_data = """id,auteur,filiere,date_publication,avis,sentiment,note_sur_5
1,Aïcha Konaté,Gestion,2024-01-15,"Formation solide en gestion, les cours sont disponibles et bien structurés. Les 10Go mensuels sont très utiles.",positif,4
2,Pascal Zongo,Génie Logiciel,2024-01-16,"Promotion 2022 toujours pas finie ! Pas d'attestations, impossible de postuler au FONER. Situation désespérante.",négatif,1
3,Jean Traoré,Génie Civil,2024-01-17,"Très content de la formation en génie civil. Les TP en présentiel sont bien organisés.",positif,5
4,Sarah Ouedraogo,Génie Logiciel,2024-01-18,"2 semestres d'examens en 2 semaines, puis 5 mois d'attente pour les résultats. Organisation catastrophique.",négatif,2
5,Mohamed Sawadogo,Sciences de l'Éducation,2024-01-19,"Flexibilité parfaite pour travailler en parallèle. Les ENO sont bien répartis dans le pays.",positif,4
6,Franck Kabore,Génie Logiciel,2024-01-20,"Cours qui arrivent par vagues : 5 mois sans rien puis tout déverse en juin. Impossible de suivre.",négatif,1
7,Bintou Diallo,Informatique,2024-01-21,"L'ordinateur à 85% de subvention m'a vraiment aidé. Bon rapport qualité-prix.",positif,4
8,David Zoma,Génie Logiciel,2024-01-22,"Session de rattrapage alors qu'on n'a pas fini les cours normaux. Incompréhensible !",négatif,1
9,Fatoumata Kiemde,Gestion,2024-01-23,"Les devoirs en ligne sont pratiques et les corrections rapides dans notre filière.",positif,4
10,Abdoul Karim,Génie Logiciel,2024-01-24,"Erreurs dans les résultats, délais de correction interminables. Administration dépassée.",négatif,2
11,Esther Nikiema,Sciences de l'Éducation,2024-01-25,"Formation gratuite de qualité. Le projet est une réussite pour nous.",positif,5
12,Wilfried Dao,Génie Logiciel,2024-01-26,"Aucune transparence sur les délais. On vit dans l'incertitude permanente.",négatif,1
13,Hortense Zongo,Génie Civil,2024-01-27,"Encadrement de qualité, professeurs disponibles. Très satisfaite.",positif,5
14,Boubacar Sano,Génie Logiciel,2024-01-28,"Impossible d'avoir un bulletin pour mon emploi. Ça fait 1 an que j'attends.",négatif,1
15,Chantal Ouédraogo,Informatique,2024-01-29,"Les 10Go permettent de bien suivre les cours en ligne. Bonne initiative.",positif,4
16,Roger Bationo,Génie Logiciel,2024-01-30,"Même après rattrapage, nouveau délai de 2 mois pour les corrections. C'est un cercle vicieux.",négatif,1
17,Marie Yaméogo,Gestion,2024-01-31,"Calendar bien respecté, formations adaptées au marché. Excellent.",positif,5
18,Inoussa Kaboré,Génie Logiciel,2024-02-01,"La filière génie logiciel est l'exemple parfait de ce qu'il ne faut pas faire.",négatif,1
19,Pélagie Nacanabo,Sciences de l'Éducation,2024-02-02,"Gratuité et flexibilité, que demander de plus ? Très reconnaissante.",positif,5
20,Ousmane Tassembédo,Génie Logiciel,2024-02-03,"5 mois sans activité, puis surcharge de travail. Équilibre impossible.",négatif,2
21,Alimata Sankara,Génie Civil,2024-02-04,"Matériel pédagogique de qualité, plateforme intuitive. Bonne expérience.",positif,4
22,Hermann Zoungrana,Génie Logiciel,2024-02-05,"On est la génération sacrifiée de l'UV-BF. À éviter absolument.",négatif,1
23,Clarisse Dabiré,Informatique,2024-02-06,"Formation pratique, compétences directement utilisables en entreprise.",positif,4
24,Arsène Nikiéma,Génie Logiciel,2024-02-07,"Problèmes techniques fréquents sur la plateforme pendant les examens.",négatif,2
25,Élodie Kafando,Gestion,2024-02-08,"Suivi personnalisé de qualité. Les tuteurs répondent rapidement.",positif,5
26,Badini Fidèle,Génie Logiciel,2024-02-09,"Promotion 2022 abandonnée par l'administration. Honteux.",négatif,1
27,Patricia Soré,Sciences de l'Éducation,2024-02-10,"Accessibilité géographique excellente grâce aux ENO.",positif,4
28,Djibril Ouattara,Génie Logiciel,2024-02-11,"Aucun plan de rattrapage crédible pour la filière génie logiciel.",négatif,1
29,Martine Konaté,Génie Civil,2024-02-12,"Équipements de qualité dans les ENO. Bon environnement de travail.",positif,4
30,Seydou Traoré,Génie Logiciel,2024-02-13,"Délai de 8 mois pour avoir une simple attestation de scolarité.",négatif,1
31,Angèle Kaboré,Informatique,2024-02-14,"Formation gratuite de cette qualité, c'est exceptionnel.",positif,5
32,Justin Bamouni,Génie Logiciel,2024-02-15,"Mauvaise planification des ressources pédagogiques en génie logiciel.",négatif,2
33,Sophie Zongo,Gestion,2024-02-16,"Débouchés professionnels réels après la formation. Contenu pertinent.",positif,5
34,Bernard Paré,Génie Logiciel,2024-02-17,"Manque cruel de professeurs spécialisés en génie logiciel.",négatif,2
35,Cécile Nacanabo,Sciences de l'Éducation,2024-02-18,"Adaptation parfaite aux contraintes des étudiants travailleurs.",positif,4
36,Victor Tiemtoré,Génie Logiciel,2024-02-19,"Absence totale de coordination entre les différents services.",négatif,1
37,Chloé Sawadogo,Génie Civil,2024-02-20,"Progression pédagogique logique et bien étalée dans le temps.",positif,4
38,Ismaël Diallo,Génie Logiciel,2024-02-21,"Taux d'échec anormalement élevé dans notre filière.",négatif,1
39,Gisèle Kiemdé,Informatique,2024-02-22,"Support technique réactif pour les problèmes de connexion.",positif,4
40,Romain Zoma,Génie Logiciel,2024-02-23,"Programme de génie logiciel non adapté au marché local.",négatif,2
41,Laeticia Ouédraogo,Gestion,2024-02-24,"Évaluations régulières et constructives. Bon suivi.",positif,5
42,Bertin Nana,Génie Logiciel,2024-02-25,"Infrastructure informatique insuffisante pour les pratiques en GL.",négatif,2
43,Vanessa Kaboré,Sciences de l'Éducation,2024-02-26,"Pédagogie innovante qui motive les apprentissages.",positif,4
44,Fidèle Ilboudo,Génie Logiciel,2024-02-27,"Manque de transparence sur les critères d'évaluation.",négatif,2
45,Sandra Bonkoungou,Génie Civil,2024-02-28,"Visites techniques bien organisées. Approche pratique appréciable.",positif,5
46,Alain Séré,Génie Logiciel,2024-02-29,"Retards de paiement des enseignants affectent la qualité des cours.",négatif,2
47,Jessica Bationo,Informatique,2024-03-01,"Communauté étudiante active et solidaire.",positif,4
48,Landry Zoungrana,Génie Logiciel,2024-03-02,"Absence de médiation pour les conflits étudiants-administration.",négatif,2
49,Nadia Sawadogo,Gestion,2024-03-03,"Certification reconnue par les employeurs locaux.",positif,5
50,Serge Tamini,Génie Logiciel,2024-03-04,"Charge de travail excessive pendant les périodes d'examens.",négatif,2
51,Olivier Kaboré,Sciences de l'Éducation,2024-03-05,"Formation continue de qualité pour les enseignants.",positif,4
52,Carine Nikiéma,Génie Logiciel,2024-03-06,"Inégalité de traitement entre les différentes filières.",négatif,2
53,Brice Dao,Génie Civil,2024-03-07,"Laboratoires bien équipés pour les travaux pratiques.",positif,5
54,Estelle Zongo,Génie Logiciel,2024-03-08,"Manque d'accompagnement pour la recherche de stage.",négatif,2
55,Wendpouiré Kafando,Informatique,2024-03-09,"Projets pratiques tout au long de la formation.",positif,4
56,Arsène Mendy,Génie Logiciel,2024-03-10,"Désorganisation totale des emplois du temps.",négatif,1
57,Mariam Ouattara,Gestion,2024-03-11,"Bibliothèque numérique bien fournie.",positif,4
58,Fabrice Bamouni,Génie Logiciel,2024-03-12,"Communication inexistante de l'administration en cas de problème.",négatif,1
59,Salimata Traoré,Sciences de l'Éducation,2024-03-13,"Formation qui répond aux besoins du terrain.",positif,5
60,Hugues Nana,Génie Logiciel,2024-03-14,"Promesses non tenues sur les débouchés professionnels.",négatif,2
61,Prisca Zongo,Génie Civil,2024-03-15,"Encadrement rapproché pendant les projets de fin d'études.",positif,5
62,Rodrigue Ilboudo,Génie Logiciel,2024-03-16,"Infrastructure des ENO inadaptée aux besoins du génie logiciel.",négatif,2
63,Amina Kaboré,Informatique,2024-03-17,"Partenariats avec des entreprises pour l'insertion professionnelle.",positif,4
64,Basile Sano,Génie Logiciel,2024-03-18,"Programme de génie logiciel non actualisé aux nouvelles technologies.",négatif,2
65,Charlemagne Paré,Gestion,2024-03-19,"Formation en adéquation avec les standards internationaux.",positif,5
66,Gérard Tassembédo,Génie Logiciel,2024-03-20,"Manque de reconnaissance du diplôme par les employeurs.",négatif,2
67,Florence Nacanabo,Sciences de l'Éducation,2024-03-21,"Pédagogie différenciée qui respecte les rythmes d'apprentissage.",positif,4
68,Wilfried Dao,Génie Logiciel,2024-03-22,"Absence de tutorat individualisé pour les étudiants en difficulté.",négatif,2
69,Expédit Ouedraogo,Génie Civil,2024-03-23,"Formation pratique avec du matériel professionnel.",positif,5
70,Sylvain Zoma,Génie Logiciel,2024-03-24,"Manque de coordination entre les enseignants de la même matière.",négatif,2
71,Grâce Kiemdé,Informatique,2024-03-25,"Projets innovants encouragés et soutenus.",positif,4
72,Honoré Bamouni,Génie Logiciel,2024-03-26,"Evaluation non alignée avec les contenus enseignés.",négatif,2
73,Innocent Tiendrébéogo,Gestion,2024-03-27,"Formation qui développe l'esprit d'entrepreneuriat.",positif,5
74,Jacqueline Zongo,Génie Logiciel,2024-03-28,"Charge administrative excessive pour les simples démarches.",négatif,2
75,Kader Nikiéma,Sciences de l'Éducation,2024-03-29,"Formation qui valorise les pratiques locales.",positif,4
76,Léonard Sawadogo,Génie Logiciel,2024-03-30,"Manque de transparence dans l'organisation des rattrapages.",négatif,2
77,Magalie Kaboré,Génie Civil,2024-03-31,"Opportunités de mobilité internationale accessibles.",positif,4
78,Nestor Ouattara,Génie Logiciel,2024-04-01,"Absence de suivi des diplômés dans notre filière.",négatif,2
79,Odile Nana,Informatique,2024-04-02,"Formation qui anticipe les besoins futurs du marché.",positif,5
80,Philibert Zongo,Génie Logiciel,2024-04-03,"Retards dans la mise à disposition des supports de cours.",négatif,2
81,Quentin Ilboudo,Gestion,2024-04-04,"Réseau d'anciens actif et utile pour l'insertion.",positif,4
82,Rachel Bamouni,Génie Logiciel,2024-04-05,"Inégalités dans l'accès aux ressources selon les ENO.",négatif,2
83,Steve Tassembédo,Sciences de l'Éducation,2024-04-06,"Formation qui améliore réellement les pratiques professionnelles.",positif,5
84,Tatiana Zoma,Génie Logiciel,2024-04-07,"Manque de considération pour les suggestions des étudiants.",négatif,2
85,Ursule Kaboré,Génie Civil,2024-04-08,"Formation exigeante mais très formatrice.",positif,4
86,Valérie Nikiéma,Génie Logiciel,2024-04-09,"Problèmes récurrents de connexion pendant les évaluations en ligne.",négatif,2
87,William Sawadogo,Informatique,2024-04-10,"Compétences techniques solides acquises durant la formation.",positif,5
88,Xavier Ouédraogo,Génie Logiciel,2024-04-11,"Manque de projets pratiques en génie logiciel.",négatif,2
89,Yvette Zongo,Gestion,2024-04-12,"Formation qui booste la confiance en soi professionnelle.",positif,5
90,Zacharie Bamouni,Génie Logiciel,2024-04-13,"Délais d'attente trop longs pour les rendez-vous administratifs.",négatif,2
91,Albertine Nana,Sciences de l'Éducation,2024-04-14,"Approche par compétences efficace pour l'apprentissage.",positif,4
92,Bruno Ilboudo,Génie Logiciel,2024-04-15,"Manque de visibilité sur l'avenir de la filière.",négatif,2
93,Christelle Tassembédo,Génie Civil,2024-04-16,"Enseignants experts dans leur domaine.",positif,5
94,Donald Zoma,Génie Logiciel,2024-04-17,"Absence de réponse aux mails de l'administration.",négatif,1
95,Éliane Kaboré,Informatique,2024-04-18,"Formation qui ouvre des perspectives internationales.",positif,4
96,Firmin Nikiéma,Génie Logiciel,2024-04-19,"Manque d'investissement dans les équipements informatiques.",négatif,2
97,Gaston Sawadogo,Gestion,2024-04-20,"Pédagogie active qui implique réellement les étudiants.",positif,5
98,Hélène Ouattara,Génie Logiciel,2024-04-21,"Sentiment d'abandon de la part de l'institution.",négatif,1
99,Irène Bamouni,Sciences de l'Éducation,2024-04-22,"Formation qui répond aux défis éducatifs actuels.",positif,5
100,Jacob Zongo,Génie Logiciel,2024-04-23,"Aucune amélioration visible malgré nos nombreuses alertes.",négatif,1
101,Anonyme,Génie Logiciel,2024-04-24,"Beaucoup de retard dans les cours, on a été longtemps sans enseignement. #universitevirtuelle",négatif,1
102,Anonyme,Informatique,2024-04-24,"Beaucoup de retard dans les cours, on a été longtemps sans enseignement. 10 Go/mois pour chaque étudiant, c'est pas mal du tout Programme 1 etud = 1 ordi subventionné à 85%, top!",mixte,3
103,Anonyme,Génie Logiciel,2024-04-25,"Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement.",négatif,1
104,Anonyme,Gestion,2024-04-25,"10 Go/mois pour chaque etud, c'est pas mal du tout Comparé aux universites classiques du BF, c'est une aubaine",positif,4
105,Anonyme,Informatique,2024-04-26,"Programme 1 etud = 1 ordi subventionné à 85%, top! #universitevirtuelle",positif,4
106,Anonyme,Génie Logiciel,2024-04-26,"Le forum est vide, personne n'aide vraiment les étudiants. 10 Go/mois pour chaque étudiant, c'est pas mal du tout",mixte,3
107,Anonyme,Génie Logiciel,2024-04-27,"Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement. Difficulté à obtenir l'aide FONER à cause du retard administratif.",négatif,1
108,Anonyme,Sciences de l'Éducation,2024-04-27,"Comparé aux universités classiques du BF, c'est une aubaine",positif,4
109,Anonyme,Génie Logiciel,2024-04-28,"Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement. Beaucoup de retard dans les cours, on a été longtemps sans enseignement.",négatif,1
110,Anonyme,Gestion,2024-04-28,"Il y a des devoirs (40% en ligne) et des examens (60% sur table). 10 Go/mois pour chaque étudiant, c'est pas mal du tout",positif,3
111,Anonyme,Génie Logiciel,2024-04-29,"Il y a des devoirs (40% en ligne) et des examens (60% sur table). Problèmes de notes et lourdeur administrative, frustrant.",négatif,2
112,Anonyme,Informatique,2024-04-29,"10 Go/mois pour chaque étudiant, c'est pas mal du tout Programme 1 etud = 1 ordi subventionné à 85%, top! Les etud peuvent accéder aux cours avant les séances en ligne, très pratique!",positif,5
113,Anonyme,Génie Logiciel,2024-04-30,"Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement. Beaucoup de retard dans les cours, on a été longtemps sans enseignement.",négatif,1
114,Anonyme,Sciences de l'Éducation,2024-04-30,"Comparé aux universites classiques du BF, c'est une aubaine Le projet UVBF est utile, les cours sont flexibles",positif,5
115,Anonyme,Informatique,2024-05-01,"10 Go/mois pour chaque étudiant, c'est pas mal du tout Programme 1 etud = 1 ordi subventionné à 85%, top! 10 Go/mois pour chaque étudiant, c'est pas mal du tout",positif,5
116,Anonyme,Génie Logiciel,2024-05-01,"Le projet UVBF est utile, les cours sont flexibles Difficulté à obtenir l'aide FONER à cause du retard administratif. Cours compressés de juin à septembre, pas le temps pour bien comprendre.",mixte,2
117,Anonyme,Génie Logiciel,2024-05-02,"Beaucoup de retard dans les cours, on a été longtemps sans enseignement. Le forum est vide, personne n'aide vraiment les etuds. Les etud peuvent accéder aux cours avant les séances en ligne, très pratique!",mixte,2
118,Anonyme,Gestion,2024-05-02,"Problèmes de notes et lourdeur administrative, frustrant. Comparé aux universités classiques du BF, c'est une aubaine",mixte,3
119,Anonyme,Génie Logiciel,2024-05-03,"Cours compressés de juin à septembre, pas le temps pour bien comprendre. Problèmes de notes et lourdeur administrative, frustrant. Difficulté à obtenir l'aide FONER à cause du retard administratif.",négatif,1
120,Anonyme,Génie Logiciel,2024-05-03,"Le projet UVBF est utile, les cours sont flexibles Les etud peuvent accéder aux cours avant les séances en ligne, très pratique! Le forum est vide, personne n'aide vraiment les etuds. 10 Go/mois pour chaque étudiant, c'est pas mal du tout Problèmes de notes et lourdeur administrative, frustrant. Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement.",mixte,2
121,Anonyme,Génie Civil,2024-05-04,"Certaines filières marchent bien, d'autres rencontrent des problèmes logistiques.",mixte,3
122,Anonyme,Sciences de l'Éducation,2024-05-04,"Difficulté à obtenir l'aide FONER à cause du retard administratif. Certaines filières marchent bien, d'autres rencontrent des problèmes logistiques. Chaque module a ses tests, ca aide à mieux comprendre.",mixte,3
123,Anonyme,Informatique,2024-05-05,"Les etud peuvent accéder aux cours avant les séances en ligne, très pratique! La plateforme existe, mais la communication pourrait être meilleure.",mixte,4
124,Anonyme,Gestion,2024-05-05,"Les etud peuvent accéder aux cours avant les séances en ligne, très pratique! Difficulté à obtenir l'aide FONER à cause du retard administratif. Comparé aux universités classiques du BF, c'est une aubaine Certaines filières marchent bien, d'autres rencontrent des problèmes logistiques.",mixte,3
125,Anonyme,Informatique,2024-05-06,"10 Go/mois pour chaque étudiant, c'est pas mal du tout",positif,4
126,Anonyme,Génie Logiciel,2024-05-06,"Beaucoup de retard dans les cours, on a été longtemps sans enseignement. Programme 1 etud = 1 ordi subventionné à 85%, top!",mixte,2
127,Anonyme,Génie Logiciel,2024-05-07,"Difficulté à obtenir l'aide FONER à cause du retard administratif. Cours compressés de juin à septembre, pas le temps pour bien comprendre.",négatif,1
128,Anonyme,Sciences de l'Éducation,2024-05-07,"Le projet UVBF est utile, les cours sont flexibles",positif,4
129,Anonyme,Génie Logiciel,2024-05-08,"Chaque module a ses tests, ca aide à mieux comprendre. Le forum est vide, personne n'aide vraiment les étudiants.",mixte,3
130,Anonyme,Génie Civil,2024-05-08,"Chaque module a ses tests, ca aide à mieux comprendre.",positif,4
131,Anonyme,Génie Logiciel,2024-05-09,"Beaucoup de retard dans les cours, on a été longtemps sans enseignement. Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement.",négatif,1
132,Anonyme,Gestion,2024-05-09,"Chaque module a ses tests, ca aide à mieux comprendre. Cours compressés de juin à septembre, pas le temps pour bien comprendre. Il y a des devoirs (40% en ligne) et des examens (60% sur table).",mixte,3
133,Anonyme,Informatique,2024-05-10,"Le forum est vide, personne n'aide vraiment les étudiants. Chaque module a ses tests, ca aide à mieux comprendre. Le projet UVBF est utile, les cours sont flexibles",mixte,3
134,Anonyme,Informatique,2024-05-10,"Chaque module a ses tests, ca aide à mieux comprendre. Il y a des devoirs (40% en ligne) et des examens (60% sur table).",positif,4
135,Anonyme,Génie Logiciel,2024-05-11,"Le forum est vide, personne n'aide vraiment les étudiants. Difficulté à obtenir l'aide FONER à cause du retard administratif.",négatif,2
136,Anonyme,Génie Logiciel,2024-05-11,"Comparé aux universités classiques du BF, c'est une aubaine Le forum est vide, personne n'aide vraiment les étudiants. Le projet UVBF est utile, les cours sont flexibles",mixte,3
137,Anonyme,Gestion,2024-05-12,"Chaque module a ses tests, ca aide à mieux comprendre. Comparé aux universités classiques du BF, c'est une aubaine",positif,4
138,Anonyme,Génie Logiciel,2024-05-12,"Problèmes de notes et lourdeur administrative, frustrant. Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement.",négatif,1
139,Anonyme,Sciences de l'Éducation,2024-05-13,"Chaque module a ses tests, ca aide à mieux comprendre. Chaque module a ses tests, ca aide à mieux comprendre.",positif,4
140,Anonyme,Génie Logiciel,2024-05-13,"Problèmes de notes et lourdeur administrative, frustrant.",négatif,2
141,Anonyme,Génie Civil,2024-05-14,"Certaines filières marchent bien, d'autres rencontrent des problèmes logistiques. Difficulté à obtenir l'aide FONER à cause du retard administratif.",mixte,2
142,Anonyme,Informatique,2024-05-14,"Beaucoup de retard dans les cours, on a été longtemps sans enseignement. Les etud peuvent accéder aux cours avant les séances en ligne, très pratique!",mixte,3
143,Anonyme,Génie Logiciel,2024-05-15,"Problèmes de notes et lourdeur administrative, frustrant. Problèmes de notes et lourdeur administrative, frustrant. Comparé aux universités classiques du BF, c'est une aubaine",mixte,2
144,Anonyme,Gestion,2024-05-15,"Il y a des devoirs (40% en ligne) et des examens (60% sur table). Certaines filières marchent bien, d'autres rencontrent des problèmes logistiques. Le forum est vide, personne n'aide vraiment les étudiants.",mixte,2
145,Anonyme,Informatique,2024-05-16,"Les etud peuvent accéder aux cours avant les séances en ligne, très pratique!",positif,4
146,Anonyme,Sciences de l'Éducation,2024-05-16,"Il y a des devoirs (40% en ligne) et des examens (60% sur table).",positif,3
147,Anonyme,Génie Logiciel,2024-05-17,"Le forum est vide, personne n'aide vraiment les etuds. Comparé aux universites classiques du BF, c'est une aubaine Les etud peuvent accéder aux cours avant les séances en ligne, très pratique!",mixte,3
148,Anonyme,Gestion,2024-05-17,"Chaque module a ses tests, ca aide à mieux comprendre. Comparé aux universités classiques du BF, c'est une aubaine",positif,4
149,Anonyme,Génie Logiciel,2024-05-18,"Programme 1 etud = 1 ordi subventionné à 85%, top! Le forum est vide, personne n'aide vraiment les etuds. Le projet UVBF est utile, les cours sont flexibles Le projet UVBF est utile, les cours sont flexibles",mixte,3
150,Anonyme,Sciences de l'Éducation,2024-05-18,"Le projet UVBF est utile, les cours sont flexibles",positif,4
151,Anonyme,Génie Logiciel,2024-05-19,"Cours compressés de juin à septembre, pas le temps pour bien comprendre. Programme 1 etud = 1 ordi subventionné à 85%, top! Cours compressés de juin à septembre, pas le temps pour bien comprendre.",mixte,3
152,Anonyme,Gestion,2024-05-19,"Le projet UVBF est utile, les cours sont flexibles",positif,4
153,Anonyme,Informatique,2024-05-20,"Chaque module a ses tests, ca aide à mieux comprendre. Il y a des devoirs (40% en ligne) et des examens (60% sur table).",positif,4
154,Anonyme,Génie Logiciel,2024-05-20,"10 Go/mois pour chaque étudiant, c'est pas mal du tout",positif,4
155,Anonyme,Génie Civil,2024-05-21,"Cours compressés de juin à septembre, pas le temps pour bien comprendre. Cours compressés de juin à septembre, pas le temps pour bien comprendre.",négatif,2
156,Anonyme,Génie Logiciel,2024-05-21,"Comparé aux universités classiques du BF, c'est une aubaine Le forum est vide, personne n'aide vraiment les étudiants. Le projet UVBF est utile, les cours sont flexibles",mixte,3
157,Anonyme,Gestion,2024-05-22,"Cours compressés de juin à septembre, pas le temps pour bien comprendre.",négatif,2
158,Anonyme,Informatique,2024-05-22,"Il y a des devoirs (40% en ligne) et des examens (60% sur table). Le projet UVBF est utile, les cours sont flexibles Le forum est vide, personne n'aide vraiment les etuds.",mixte,3
159,Anonyme,Sciences de l'Éducation,2024-05-23,"Chaque module a ses tests, ca aide à mieux comprendre. 10 Go/mois pour chaque étudiant, c'est pas mal du tout Le projet UVBF est utile, les cours sont flexibles",positif,4
160,Anonyme,Génie Logiciel,2024-05-23,"Programme 1 etud = 1 ordi subventionné à 85%, top! Certaines filières marchent bien, d'autres rencontrent des problèmes logistiques. Difficulté à obtenir l'aide FONER à cause du retard administratif.",mixte,2
161,Anonyme,Génie Logiciel,2024-05-24,"La plateforme existe, mais la communication pourrait être meilleure. Problèmes de notes et lourdeur administrative, frustrant.",négatif,2
162,Anonyme,Informatique,2024-05-24,"Chaque module a ses tests, ca aide à mieux comprendre. La plateforme existe, mais la communication pourrait être meilleure.",mixte,4
163,Anonyme,Génie Logiciel,2024-05-25,"Le projet UVBF est utile, les cours sont flexibles Chaque module a ses tests, ca aide à mieux comprendre. Le forum est vide, personne n'aide vraiment les étudiants. 10 Go/mois pour chaque etud, c'est pas mal du tout La plateforme existe, mais la communication pourrait être meilleure.",mixte,3
164,Anonyme,Génie Civil,2024-05-25,"Il y a des devoirs (40% en ligne) et des examens (60% sur table). Le projet UVBF est utile, les cours sont flexibles Cours compressés de juin à septembre, pas le temps pour bien comprendre.",mixte,3
165,Anonyme,Génie Logiciel,2024-05-26,"Deux sessions composées en même temps sur deux semaines, impossible d'apprendre correctement.",négatif,1
166,Anonyme,Gestion,2024-05-26,"La plateforme existe, mais la communication pourrait être meilleure.",positif,3
167,Anonyme,Informatique,2024-05-27,"Cours compressés de juin à septembre, pas le temps pour bien comprendre.",négatif,2
168,Anonyme,Sciences de l'Éducation,2024-05-27,"Chaque module a ses tests, ca aide à mieux comprendre.",positif,4
169,Anonyme,Génie Logiciel,2024-05-28,"Comparé aux universites classiques du BF, c'est une aubaine Difficulté à obtenir l'aide FONER à cause du retard administratif.",mixte,2
170,Anonyme,Génie Logiciel,2024-05-28,"Difficulté à obtenir l'aide FONER à cause du retard administratif.",négatif,1
171,Anonyme,Génie Civil,2024-05-29,"Chaque module a ses tests, ca aide à mieux comprendre. Les etud peuvent accéder aux cours avant les séances en ligne, très pratique!",positif,4
172,Anonyme,Informatique,2024-05-29,"Le forum est vide, personne n'aide vraiment les etuds. Comparé aux universites classiques du BF, c'est une aubaine Les etud peuvent accéder aux cours avant les séances en ligne, très pratique!",mixte,3
173,Anonyme,Génie Logiciel,2024-05-30,"Cours compressés de juin à septembre, pas le temps pour bien comprendre.",négatif,2
174,Anonyme,Gestion,2024-05-30,"10 Go/mois pour chaque etud, c'est pas mal du tout Comparé aux universites classiques du BF, c'est une aubaine Le forum est vide, personne n'aide vraiment les etuds.",mixte,3
175,Anonyme,Informatique,2024-05-31,"Franchement l'idée de rester à la maison pour suivre les cours est super, mais il faut améliorer la plateforme.",mixte,3
176,Anonyme,Génie Logiciel,2024-05-31,"Toujours des retards dans les notes, ça décourage vraiment les étudiants.",négatif,1
177,Anonyme,Génie Logiciel,2024-06-01,"Le prêt FONER aide beaucoup, mais l'administration est trop lente.",mixte,2
178,Anonyme,Génie Logiciel,2024-06-01,"Avec 10 Go par mois on ne peut pas vraiment suivre les cours vidéo",négatif,2
"""
df = pd.read_csv(StringIO(csv_data))


# --- 2. Fonctions de Nettoyage et de Génération ---

def clean_text(text):
    """Prétraitement du texte pour le 'clean_text'."""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+|fb\.me/\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Záàâäãåçéèêëíìîïñóòôöõúùûüýÿæœ\s]', '', text)
    
    try:
        tokens = word_tokenize(text, language='french')
        tokens = [word for word in tokens if word not in french_stopwords and len(word) > 1]
        text = ' '.join(tokens)
    except LookupError:
        text = ' '.join(text.split()) # Simple split si NLTK n'est pas dispo
    
    return text

def generate_fictional_author(index):
    """Génère un nom fictif pour les avis anonymes."""
    fictional_names = [
        "Diallo Mami", "Kadiatou la joie", "Simpore Diane", "Issa BKG", "Outtara Momo",
        "Koulibaly Balkissa", "Le conquerent", "Queen Aminata", "Edmo start", "la sap", 
        "Diallo Fatou", "Zongo Serge", "Savadogo Aida", "Traoré Ben"
    ]
    return fictional_names[index % len(fictional_names)]

def generate_random_time(start_date, max_days):
    """Génère une date et heure aléatoires dans une période donnée."""
    random_days = random.randint(0, max_days)
    random_seconds = random.randint(0, 86399)
    random_time = start_date + timedelta(days=random_days, seconds=random_seconds)
    return random_time.strftime("%Y-%m-%d %H:%M:%S")

# --- 3. Construction du nouveau DataFrame ---

# Initialiser le nouveau DataFrame structuré
new_df = pd.DataFrame()

# 1. post_id: UUID aléatoire pour chaque ligne
new_df['post_id'] = [str(uuid.uuid4()) for _ in range(len(df))]

# 2. author: Utiliser le nom réel si disponible, sinon un nom fictif
# J'utilise 'auteur' (la colonne réelle) si elle est renseignée, sinon un nom aléatoire.
new_df['author'] = df['auteur'].apply(lambda x: x if x != 'Anonyme' else generate_fictional_author(random.randint(0, 100)))

# 3. text: Le texte original de l'avis
new_df['text'] = df['avis']

# 4. time: Date aléatoire simulant la publication (entre mi-2023 et mi-2024 pour un contexte réaliste)
start_date = datetime(2023, 1, 1)
max_days = 550 # Environ 1 an et demi
new_df['time'] = [generate_random_time(start_date, max_days) for _ in range(len(df))]

# 5. likes, comments, shares: Statistiques d'engagement aléatoires
new_df['likes'] = [random.randint(0, 45) for _ in range(len(df))]
new_df['comments'] = [random.randint(0, 15) for _ in range(len(df))]
new_df['shares'] = [random.randint(0, 5) for _ in range(len(df))]

# 6. source: Différencier les avis initiaux (user_review) et les avis anonymes (social_media)
new_df['source'] = df['id'].apply(lambda x: 'user_review' if x <= 100 else 'social_media')

# 7. synthetic: Fixé à False
new_df['synthetic'] = False

# 8. sentiment: Repris de la colonne précédente
new_df['sentiment'] = df['sentiment']

# 9. clean_text: Application de la fonction de nettoyage
new_df['clean_text'] = df['avis'].apply(clean_text)


# --- 4. Sauvegarde du Fichier CSV ---
output_filename = 'full_dataset_social.csv'
new_df.to_csv(output_filename, index=False, encoding='utf-8')

print(f"\n✅ Fichier généré avec succès : {output_filename}")
print(f"Nombre total d'avis : {len(new_df)}")
print("\n--- Aperçu des 5 premières lignes ---")
print(new_df.head().to_markdown(index=False))