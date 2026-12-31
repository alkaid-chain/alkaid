# Alkaid

[English](README.md) | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Русский](README.ru.md)

Alkaid （摇光， la séptima estrella de la Osa Mayor) es una red L1
independiente de inferencia: los mineros hacen trabajo de inferencia,
cobran por el trabajo y pierden su garantía si hacen trampa. Los modelos
se dividen matemáticamente en fragmentos (shards); cualquier hardware puede
tomar un fragmento y computar. Una especificación entera fija la aritmética,
así que verificar es tan simple como un hash: se recalcula un fragmento al
azar, se comparan los hashes, y un solo bit alterado siempre se detecta.

## ¿Qué es Alkaid?

- **El cómputo en sí es el valor.** La inferencia tiene compradores reales,
  la electricidad es un costo real y los dispositivos ociosos son un
  excedente real. La cadena solo lleva la contabilidad y la verificación.
- **Los precios nacen de los intercambios.** La plataforma no fija precios.
  Los mineros cotizan según sus costos, los compradores pujan según su
  presupuesto y el precio de cierre se forma en el mercado. La plataforma
  solo empareja, custodia en escrow, liquida y publica los precios cerrados.
- **Emisión cero.** Sin recompensas por bloque ni grifo (faucet). El ingreso
  del minero viene solo de pedidos reales pagados; el ACU génesis/de sistema
  no es canjeable ni puede lavarse hasta volverse canjeable. ACU es la
  unidad de cuenta propia de Alkaid (1 ACU = 1e18 FLOPs de referencia), sin
  ancla a ninguna moneda externa. El símbolo de cantidad es **∀**
  (∀100 = 100 ACU); por ahora las cantidades se escriben en ACU y cambiarán
  gradualmente. El código y las API usan ACU / micro-ACU.
- **Fragmentos, cualquier hardware.** Aceleradores profesionales, GPU/NPU,
  tarjetas gráficas viejas, CPU, placas de desarrollo, routers, relojes:
  cada uno toma fragmentos en proporción a su cómputo y gana en
  consecuencia. No hay umbral de modelo completo. Los expertos MoE son
  fronteras naturales de fragmento, así que modelos gigantes (clase
  DeepSeek/GLM/Kimi) pueden ser ensamblados por el enjambre.
- **Especificación entera, exacta al bit.** Las activaciones son int32 de
  punto fijo, los pesos int16 y las no linealidades tablas de búsqueda. La
  suma entera es asociativa, así que cualquier orden paralelo da una salida
  idéntica bit a bit; los kernels sin punto flotante por dentro pueden usar
  kernels enteros de última generación y seguir siendo verificables. Verificar
  es recalcular al azar y comparar el hash: sin tolerancia, sin puntuación.
- **La latencia y la estabilidad se compran con redundancia.** Los fragmentos
  compiten entre réplicas, se programan por localidad y conmutan
  automáticamente al caer; una puja mayor compra réplicas más amplias, así
  que el SLA es ajustable de forma continua. Al mismo precio, un enjambre sin
  punto único de fallo es más estable que un servicio de un solo punto. Las
  cabezas de predicción multitoken MTP aportan decodificación especulativa
  para recortar la profundidad de un solo flujo.
- **Los pesos se distribuyen entre pares.** Los pesos de fragmento se
  direccionan por contenido; los mineros descargan un fragmento de vecinos
  que lo tienen y verifican el hash. Si el enjambre no tiene copia, obtienen
  los pesos originales, fragmentan localmente y se vuelven una nueva fuente.
- **Totalmente descentralizado.** El cliente lleva un nodo y expone una API
  compatible con OpenAI en `127.0.0.1` local; las aplicaciones se conectan a
  localhost. Los dominios y pasarelas no son requisitos de arquitectura.
  Compradores, mineros y validadores son roles del mismo software.
- **Especificación fija, implementación abierta.** La cadena fija solo la
  especificación entera, la verificación y las reglas de liquidación.
  Lenguaje, kernels, hardware y optimización compiten libremente: el camino
  de Bitcoin.

Dos niveles de minero: el alquiler reservado compra determinismo
(deducciones por SLA, garantías realmente bloqueadas en cadena) y el trabajo
spot come capacidad ociosa (arranque sin stake, el ingreso repone el stake
automáticamente). Ver `doc/LEASE.md`.

## Estado (etiquetado honesto)

Testnet en marcha (lanzada el 2026-12-27). Hecho: cadena y billetera,
liquidación automática con escrow en la pasarela, niveles reservado/spot con
sondas simultáneas anti-Sybil, bloqueo/confiscación de garantías en cadena,
mineros de fragmentos con ensamblado en pipeline en la pasarela, detección de
trampas y confiscación de extremo a extremo, auditoría red-team y correcciones
(`doc/REDTEAM.md`), pruebas formales de las reglas de la cadena y de la
pasarela (`formal/`, en curso).

No hecho: validador único (BFT multivalidador aún no), primer minero y
comprador externos reales, vía de compra de ACU sin decidir, prueba de
identidad de modelo para el modo de modelo completo (el modo por fragmentos ya
lo resuelve exacto al bit), caché KV de fragmentos y el motor rápido en C
(`shard-c/`, en curso), empaquetado del cliente descentralizado. Los modelos
de código cerrado no pueden unirse: sin pesos públicos no hay nada que
fragmentar ni verificar.

## Compilación

```sh
# Cadena y billetera (Rust)
cd alkaid-chain && cargo build --release && cargo test

# Pasarela / minero (Python 3, biblioteca estándar + numpy)
python3 -m cin.miner --help        # minero (incluye modo --shard)
./install.sh                        # instalación de minero en un clic
```

Detalles del minero: `doc/MINER-README.md`. Documentos de diseño: `doc/`.
Especificación entera de fragmentos e informe de experimentos:
`doc/shard-spec/`.

## Licencia

Alkaid se publica bajo los términos de la licencia MIT. Ver `LICENSE`.

## Proceso de desarrollo

La rama `main` se compila y prueba regularmente, pero no se garantiza que sea
completamente estable. El flujo de contribución está descrito en
`CONTRIBUTING.md`.

## Pruebas

Las pruebas y la revisión de código son el cuello de botella del desarrollo.
Se recomienda encarecidamente escribir pruebas unitarias para el código nuevo.
La suite completa se ejecuta con:

```sh
./test.sh
```

Los cambios deben ser probados por alguien distinto de quien escribió el
código. Esto es especialmente importante en cambios grandes o de alto riesgo.

## Traducciones

Las traducciones del README viven junto a este archivo (`README.zh-CN.md`,
`README.ja.md`, `README.ko.md`, `README.es.md`, `README.ru.md`). La versión
en inglés es la canónica; las traducciones deben seguirla. Las correcciones de
traducción son bienvenidas como pull requests.
