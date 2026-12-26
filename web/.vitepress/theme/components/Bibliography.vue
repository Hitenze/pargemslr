<script setup lang="ts">
import { allReferences } from "../references";
import ReferenceEntry from "./ReferenceEntry.vue";
</script>

<template>
    <ul class="bibliography">
        <li v-for="reference in allReferences" :key="reference.id" :id="reference.id">
            <ReferenceEntry :reference="reference" />
        </li>
    </ul>
</template>
