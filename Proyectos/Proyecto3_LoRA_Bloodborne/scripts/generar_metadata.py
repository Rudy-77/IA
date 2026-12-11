"""Genera dataset/metadata.jsonl con un caption distinto por imagen.

Escribí cada caption mirando la imagen: sujeto, escena, luz, colores y composición.
Todos empiezan con la misma frase de estilo para que el LoRA la asocie al dominio.
"""
import json
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "dataset"
ESTILO = "bloodborne concept art, "

CAPTIONS = {
    1: "a lone hunter in a tricorn hat and long coat seen from behind, walking down a foggy cobblestone street toward a tall clock tower under a pale moon, holding a saw cleaver, cold blue-grey tones",
    2: "a huge dark victorian gothic mansion with pointed towers and many windows at night, a small hooded figure with a lantern on the street at the lower left, deep blue and black tones",
    3: "an abandoned surgery room with a corpse lying on a table, shelves of glass bottles, a wooden cabinet, a chandelier and skylights letting in pale blue light",
    4: "a long ruined hospital corridor with tall arched windows, an overturned wheelchair, scattered papers on the wooden floor, chandeliers and a closed door at the end, cold grey light",
    5: "a massive stone archway with a carved frieze over a dark tunnel in a gloomy street, wooden scaffolding beams, a tiny hunter holding a lantern at the lower left, murky grey-brown tones",
    6: "a narrow gothic alley under a tall stone arch bridge with hanging laundry, brick buildings with lit windows and a few lamps, muddy brown and grey fog",
    7: "a vast ruined hall with a high wooden vaulted ceiling, a tall arched window sending beams of light through dust, an open pit in the floor with wooden scaffolding, cold blue-grey light",
    8: "a grand stone bridge with arches and an ornate wrought iron fence in the foreground, lamp posts on the parapet, an overcast sky and distant gothic spires, pale grey tones",
    9: "a gothic stone shrine with a pointed canopy standing in a misty graveyard inside a ruined cathedral, bare twisted trees, an iron fence, cold blue light from a high arch",
    10: "a huge ornate wrought iron gate between stone posts with statues, a hunter with a weapon at the lower left, smoking chimneys and a full moon behind dark clouds",
    11: "a graveyard terrace with a stone statue of a robed woman in a pointed gothic niche, tombstones and stone steps covered in dead autumn leaves, warm amber light and bare trees",
    12: "a leaning ruined gothic tower and mansion shrouded in thick mist, dark carved stone facade, cold grey-blue fog at the base, a faint moon at the top right",
    13: "the interior of a dark cathedral with a bare twisted tree growing over a candle-lit altar, a statue on top, tall stone pillars on both sides, golden candlelight in the darkness",
    14: "a sprawling gothic city of pointed spires and mansions at night with warm lit windows, bare twisted trees in the foreground, a stormy blue sky with a full moon behind clouds",
    15: "an aerial view of crowded gothic rooftops and chimneys in smoky dusk, a domed tower in the foreground, a hazy pinkish sky and dark brown tones",
    16: "a towering narrow alley of crooked multi-storey gothic buildings with bridges between them, warm brown and orange haze, a small figure at the bottom",
    17: "the interior of a huge gothic cathedral hall with a hanging mass of red flesh and tattered cloth in the center, dark pillars and arches, a tiny hunter with a torch kneeling at the lower left",
    18: "a muddy graveyard village at dusk with rows of crooked tombstones, broken carriage wheels and cottages, a hunter in a long coat and hat walking away between the graves, warm sepia haze and small lanterns",
    19: "a hunter in a wide-brimmed hat seen from the side facing a cave-like opening in a wall of old tombstones and overgrown stone, dry tall grass, brown and olive tones",
    20: "a round stone watchtower with a pointed copper roof and a wooden balcony attached to a ruined wall, a tiny red figure at a doorway at the bottom, stormy yellow-grey clouds",
    21: "a dark cavernous hall with hanging chains and carcasses, a wooden stair platform in the middle, a pale blue glowing portal in the background, cold grey-blue tones",
    22: "a crumbling stone tower covered in twisted bare trees with a broken wooden windmill blade, a small hunter holding a lantern at the lower left, green-grey misty swamp",
    23: "looking up inside a large circular stone chamber with a giant central gear and iron pillar, thin streams of water on the walls, a hunter holding a torch at the lower right, dim brown-olive light",
    24: "a gloomy hillside graveyard with leaning gothic tombstones and bare trees under a cloudy sky, bats flying, a hunter in a hat at the lower right and a distant stone mansion, cold blue-grey fog",
    25: "a foggy slope of broken tombstones under a heavy overcast sky, a few bare trees and a distant building on the left, crows in the air, dark blue-grey tones",
    26: "a symmetrical neoclassical domed mansion with columns and many windows under a large moon, reflected in still water, dark green and grey tones",
    27: "a ruined white stone mausoleum entrance with a carved pointed arch, ivy and cracked plaster, a dark doorway and steps, pale grey against a black background",
    28: "the interior of a gothic library with a sweeping spiral staircase, tall bookshelves, a hanging armillary lamp, a hunter in a hat holding a saw cleaver seen from behind, warm candle glow",
    29: "a hunter in a long coat and tricorn hat seen from behind holding a curved blade, a giant pale moon behind a clock tower, dark gothic spires and a tentacled creature in the background, muted purple and brown tones",
    30: "a huge ornate gothic cathedral with many spires and buttresses rising out of a murky sky, painterly brown and grey tones, dark foggy surroundings",
    31: "a ruined gothic hall with tall windows, large chandeliers hanging in a dusty haze, a hooded figure peering from the right edge, painterly grey-brown tones",
    32: "a cobblestone square among ruined gothic buildings under a giant pale pink moon, large sword-shaped grave markers stuck in the ground, snow and ice, muted pink and grey tones",
    33: "a huge gothic cathedral complex with twin clock-faced towers and a lit window under a bright full moon, misty blue-grey night, arched bridges between the buildings",
    34: "a wide staircase of bone-like rock formations leading up to a gothic cathedral with a round clock window, a hunter holding a glowing yellow lantern at the lower left, cold moonlit blue-grey",
    35: "a huge dark hall filled with hanging iron cages and tangled chains, a balcony with arches in the middle, a hunter with a torch at the lower left, green-grey light",
    36: "a ruined gothic cathedral with flying buttresses and ivy beside a flooded stone terrace, a bright moon at the top left, cold blue-green tones",
    37: "ruined gothic arcades and a broken pillar around a glowing circular rune on a cobblestone courtyard, a distant clock tower and a bright moon, a hunter at the lower left, teal blue night",
    38: "a hunter in a long coat and hat standing on rocky ground in a misty wasteland, pale white ghostly figures and mist swirls, a tall rock spire under a blood-red cloudy sky, purple and red tones",
    39: "a dark gothic castle with icicles hanging from its roof and arched door, falling snow and bare trees, tiny hooded figures at the foot of the steps, icy blue-grey tones",
    40: "a gothic castle on a rocky snow-covered island across dark water, a pale moon glowing behind clouds, black silhouette with pointed towers, grey monochrome tones",
    41: "a grand hall with two curved staircases and a red carpet, large crystal chandeliers, statues and small green windows, cold blue-violet light",
    42: "the nave of a huge gothic cathedral seen from the entrance, tall pillars, a vaulted ceiling with chandeliers, a glowing blue stained glass window at the far end and a red carpet, mossy green stone",
    43: "a throne room with a long blood-stained carpet and many candles on the floor, a pale lady in white sitting on a throne under a tall stained glass window, warm orange and red tones",
    44: "a hunter in a long coat and pointed hat walking through a field of pale flowers toward a giant moon behind a twisted red tree, wooden crosses in the mist, a small caped figure beyond, cold blue-grey tones",
    45: "a masked hunter in a tricorn hat and long coat sitting on a throne holding a sword across his knees, a huge round clock-like rose window behind him, rows of candles, grey mist, symmetrical composition",
    46: "a vast crumbling gothic city on a hillside with tall black spires, a mossy cliff path in the foreground and a pale yellow-olive misty sky",
    47: "a tall gothic tower and cathedral spires over a dark red-stained river and an arched bridge, yellow-olive hazy sky, painterly dark tones",
    48: "looking down on a giant gothic atrium with a spiral stone pillar and curving staircases with balustrades, green glowing lamps, a tiny figure at the bottom, blue-grey tones",
    49: "a tall ornate gothic clock tower with a large round rose window and pointed spires against a hazy yellow-olive sky, symmetrical front view",
    50: "a huge dark roof frame of a bell tower with a hanging bronze bell and a large round window made of many small circles letting in white light, candles along the walls, black and silver tones",
    51: "a long grey stone fortress with a heavy tiled roof and rows of small windows, its walls covered in melting drips like curtains, standing in dark water under a moonlit green-grey sky, a tiny boat and figure at the bottom",
    52: "a huge antlered wolf-like beast with long grey shaggy fur and a dark mane, crouching and clawing at the ground, full body on a plain white background",
    53: "a pale tentacled cosmic horror with huge skeletal feathered wings and many tentacles around a ribbed body with a red wound, black ink drawing on a plain white background",
    54: "a hunched tall beast covered in matted blood-red fur, dripping, with long thin legs and a curled tail, ink and paint on a plain white background",
    55: "a gaunt giant spider-like creature with a bulbous head full of glowing amber eyes and long thin spindly limbs with claws, on a plain white background",
    56: "a pale ghostly jellyfish-like mass of white smoke over a dark hairy body with a red wound and long thin tentacle limbs, on a plain white background",
}


def main():
    imgs = sorted(p.name for p in DATASET.glob("bb*.jpg"))
    assert len(imgs) == len(CAPTIONS), f"hay {len(imgs)} imágenes y {len(CAPTIONS)} captions"
    with open(DATASET / "metadata.jsonl", "w", encoding="utf-8") as f:
        for nombre in imgs:
            n = int(nombre[2:4])
            texto = ESTILO + CAPTIONS[n]
            if len(texto.split()) > 50:  # el codificador de texto de SD corta a 77 tokens
                print(f"aviso: {nombre} tiene {len(texto.split())} palabras")
            f.write(json.dumps({"file_name": nombre, "text": texto}, ensure_ascii=False) + "\n")
    print(f"metadata.jsonl con {len(imgs)} líneas")


if __name__ == "__main__":
    main()
