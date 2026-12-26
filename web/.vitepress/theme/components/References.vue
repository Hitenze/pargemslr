<script setup lang="ts">
import { withBase } from "vitepress";
import { getReference } from "../references";
import ReferenceEntry from "./ReferenceEntry.vue";

const { entries } = defineProps<{ entries: string[] }>();
</script>

<template>
    <section class="references" aria-labelledby="references">
        <h2 id="references" tabindex="-1">
            References
            <a class="header-anchor" href="#references" aria-hidden="true"></a>
        </h2>
        <ol>
            <li v-for="id in entries" :key="id" :id="`ref-${id}`">
                <ReferenceEntry :reference="getReference(id)" />
                <a
                    class="bib-link"
                    :href="withBase(`/reference/bibliography/#${id}`)"
                    >↗</a
                >
            </li>
        </ol>
    </section>
</template>
